import base64
import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from rpi.local_console.posture import forward_head_warning
from rpi.local_console.runtime import Console, ConsoleError, decode_image, validate_regions
from rpi.local_console.server import make_server


class FakeBackend:
    def __init__(self):
        self.ocr = []
        self.attention = []

    def students(self):
        return [{"id": 5, "name": "테스트"}]

    def save_attention(self, record):
        self.attention.append(record.copy())
        if len(self.attention) == 1:
            raise TimeoutError()
        return {"id": 31, "submissionId": record["submissionId"]}

    def save_ocr(self, record):
        self.ocr.append(record.copy())
        if len(self.ocr) == 1:
            return {"id": 81, "studentId": 5, "submissionId": "different"}
        return {"id": 81, "studentId": 5, "submissionId": record["submissionId"]}


class FakeCamera:
    def __init__(self, label):
        self.label = label
        self.closed = False
        self.pose_label = None
        self.forward_head = None
        self.photo_bytes = b"mock-worksheet"

    def read(self, sample):
        if not sample:
            return b"mock-preview", None, None, None
        return b"mock-preview", self.label, self.pose_label, self.forward_head

    def photo(self):
        return self.photo_bytes

    def close(self):
        self.closed = True


SELECTION = {"studentId": 5, "subject": "국어"}
UNDERSTANDING = {"understandingScore": 4}
REGIONS = [{"question_id": "sample-1", "bbox": [0, 0, 20, 10], "expected": "정답"}]
REPORT = {"score": 1, "total": 1, "questions": [
    {"question_id": "sample-1", "expected": "정답", "recognized": "정답",
     "similarity": 1.0, "is_correct": True},
]}


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.root.joinpath("sample.json").write_text(json.dumps(REGIONS, ensure_ascii=False), encoding="utf-8")
        self.backend = FakeBackend()
        self.camera = FakeCamera("집중")
        self.console = Console(self.root, backend=self.backend, camera_factory=lambda _: self.camera,
                               grader=lambda *_: REPORT)

    def wait_for(self, predicate, kind="attention"):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            status = self.console.status()[kind]
            if predicate(status):
                return status
            time.sleep(0.01)
        self.fail(f"Timed out: {status}")

    def test_posture_metrics_and_confirmation_preserve_samples(self):
        self.camera.pose_label = "바른 자세"
        self.camera.forward_head = True
        self.console.start_attention(SELECTION)
        measured = self.wait_for(lambda status: status["sampleCount"] >= 2)
        self.assertEqual(measured["uprightRatio"], 1.0)
        self.assertEqual(measured["forwardHeadCount"], 1)
        self.assertGreaterEqual(measured["postureSampleCount"], 2)
        self.camera.label = "얼굴 미검출"
        self.camera.pose_label = None
        self.camera.forward_head = None
        missed = self.wait_for(lambda status: status["latestLabel"] == "얼굴 미검출")
        self.assertEqual(missed["state"], "measuring")
        self.assertEqual(missed["sampleCount"], measured["sampleCount"])
        self.assertGreaterEqual(missed["noFaceCount"], 1)
        self.console.stop_attention(UNDERSTANDING)
        saved_result = self.wait_for(lambda status: status["state"] == "unsaved")
        self.assertEqual(saved_result["understandingScore"], 4)
        self.assertEqual(saved_result["forwardHeadCount"], 1)

    def test_attention_preview_stop_and_retry(self):
        self.assertEqual(self.console.start_attention(SELECTION)["state"], "measuring")
        self.wait_for(lambda status: status["previewReady"])
        self.assertEqual(self.console.preview(), b"mock-preview")
        with self.assertRaisesRegex(ConsoleError, "진행 중인"):
            self.console.start_attention(SELECTION)
        self.assertEqual(self.backend.attention, [])
        with self.assertRaises(ConsoleError):
            self.console.stop_attention({"understandingScore": 6})
        self.assertEqual(self.console.status()["attention"]["state"], "measuring")
        self.console.stop_attention(UNDERSTANDING)
        self.wait_for(lambda status: status["state"] == "unsaved")
        self.assertTrue(self.camera.closed)
        self.assertIsNone(self.console.preview())
        self.assertEqual(self.console.retry_attention({})["recordId"], 31)
        self.assertEqual(self.backend.attention[0], self.backend.attention[1])
        record = self.backend.attention[0]
        self.assertEqual((record["measurementSource"], record["focusedRatio"],
                          record["drowsyRatio"], record["understandingScore"]), ("CAMERA", 1.0, 0.0, 4))

    def test_no_face_does_not_save(self):
        self.camera.label = "얼굴 미검출"
        self.console.start_attention(SELECTION)
        self.wait_for(lambda status: status["latestLabel"] == "얼굴 미검출")
        self.console.stop_attention(UNDERSTANDING)
        self.wait_for(lambda status: status["state"] == "no_samples")
        self.assertEqual(self.backend.attention, [])

    def test_disconnected_camera_does_not_save(self):
        def unavailable(_):
            raise OSError()

        self.console.camera_factory = unavailable
        self.console.start_attention(SELECTION)
        self.wait_for(lambda status: status["state"] == "camera_error")
        self.assertIsNone(self.console.preview())
        self.assertEqual(self.backend.attention, [])

    def test_ocr_review_and_retries_need_matching_acknowledgement(self):
        self.assertEqual(self.console.list_templates(), [{"id": "sample", "name": "sample"}])
        image = base64.b64encode(b"mock-worksheet").decode("ascii")
        self.console = Console(self.root, backend=self.backend, grader=lambda *_: REPORT, demo=True)
        result = self.console.grade_ocr({**SELECTION, "templateId": "sample", "image": image})
        self.assertEqual((result["state"], result["score"], result["questions"][0]["recognized"]), ("unsaved", 1, "정답"))
        self.assertEqual(self.console.retry_ocr({})["recordId"], 81)
        self.assertEqual(self.backend.ocr[0], self.backend.ocr[1])
        self.assertNotIn("image", self.backend.ocr[0])

    def test_camera_retake_uses_the_confirmed_photo_once(self):
        def camera_factory(_):
            camera = FakeCamera("집중")
            cameras.append(camera)
            camera.photo_bytes = f"photo-{len(cameras)}".encode("ascii")
            return camera

        def grader(raw, regions):
            self.assertEqual(regions, REGIONS)
            graded.append(raw)
            return REPORT

        cameras = []
        graded = []
        self.console.camera_factory = camera_factory
        self.console.grader = grader
        data = {**SELECTION, "templateId": "sample"}
        with self.assertRaises(ConsoleError):
            self.console.grade_ocr({**data, "image": "aW1hZ2U="})
        with self.assertRaises(ConsoleError):
            self.console.grade_ocr(data)
        self.console.start_ocr_preview({})
        self.wait_for(lambda status: status["previewReady"], "ocr")
        self.assertEqual(self.console.ocr_preview(), b"photo-1")
        with self.assertRaises(ConsoleError) as conflict:
            self.console.start_attention(SELECTION)
        self.assertEqual(conflict.exception.status, 409)

        first = self.console.capture_ocr({})["captureId"]
        self.assertEqual(self.console.get_ocr_photo(first), b"photo-1")
        second = self.console.capture_ocr({})["captureId"]
        self.assertNotEqual(first, second)
        self.assertIsNone(self.console.get_ocr_photo(first))
        with self.assertRaises(ConsoleError):
            self.console.grade_ocr({**data, "captureId": first})
        with self.assertRaises(ConsoleError):
            self.console.grade_ocr(data)
        self.assertEqual(self.console.grade_ocr({**data, "captureId": second})["state"], "unsaved")
        self.assertIsNone(self.console.get_ocr_photo(second))
        self.assertEqual(self.console.retry_ocr({})["state"], "saved")
        with self.assertRaises(ConsoleError):
            self.console.grade_ocr({**data, "captureId": second})
        self.assertEqual(graded, [b"photo-2"])
        self.assertTrue(all(camera.closed for camera in cameras))
        self.assertNotIn("image", self.backend.ocr[-1])

    def test_unapproved_student_and_invalid_image_fail_before_capture(self):
        with self.assertRaises(ConsoleError) as raised:
            self.console.start_attention({**SELECTION, "studentId": 6})
        self.assertEqual(raised.exception.status, 403)
        with self.assertRaises(ConsoleError):
            decode_image("data:image/png;base64,!!!")
        with self.assertRaises(ConsoleError):
            validate_regions(REGIONS, 3, 3)
        self.assertEqual(self.console.status()["attention"]["state"], "idle")

    def test_http_origin_private_paths_and_preview(self):
        self.root.joinpath("index.html").write_text("local console", encoding="utf-8")
        with make_server(0, self.console, static=self.root) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)

            def request(method, path, data=None, headers=None):
                connection.request(method, path, body=data, headers=headers or {})
                response = connection.getresponse()
                return response.status, response.read(), response.getheader("Cache-Control")

            try:
                self.assertEqual(request("GET", "/"), (200, b"local console", "no-store"))
                self.assertEqual(request("GET", "/sample.json")[0], 404)
                self.assertEqual(request("GET", "/camera.jpg")[0], 404)
                self.assertEqual(request("GET", "/api/status", headers={"Host": "foreign.test"})[0], 403)
                remote = {"Origin": "https://foreign.test", "Content-Type": "application/json"}
                self.assertEqual(request("POST", "/api/attention/stop", "{}", remote)[0], 403)
                local = {"Origin": f"http://127.0.0.1:{server.server_port}", "Content-Type": "application/json"}
                self.assertEqual(request("POST", "/api/attention/start", json.dumps(SELECTION), local)[0], 200)
                self.wait_for(lambda status: status["previewReady"])
                self.assertEqual(request("GET", "/camera.jpg"), (200, b"mock-preview", "no-store"))
                self.assertEqual(request("POST", "/api/attention/stop", json.dumps(UNDERSTANDING), local)[0], 200)
                self.wait_for(lambda status: status["state"] == "unsaved")
            finally:
                connection.close()
                server.shutdown()
                thread.join()


class PostureTest(unittest.TestCase):
    def test_forward_head_distinguishes_alignment_and_camera_direction(self):
        keypoints = [(0, 0, 0)] * 17
        keypoints[0] = (240, 110, 0.9)
        keypoints[3] = (205, 110, 0.9)
        keypoints[5] = (195, 160, 0.9)
        keypoints[6] = (205, 160, 0.9)
        shape = (360, 480, 3)
        self.assertIs(forward_head_warning(keypoints, shape), False)
        keypoints[0] = (272, 110, 0.9)
        keypoints[3] = (237, 110, 0.9)
        self.assertIs(forward_head_warning(keypoints, shape), True)
        mirrored = [(479 - x, y, confidence) for x, y, confidence in keypoints]
        self.assertIs(forward_head_warning(mirrored, shape), True)
        keypoints[4] = (295, 110, 0.9)
        self.assertIsNone(forward_head_warning(keypoints, shape))


if __name__ == "__main__":
    unittest.main()
