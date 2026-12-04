import base64
import binascii
import json
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO
from urllib.parse import urlsplit


MAX_IMAGE_BYTES = 6 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
TEMPLATE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
ENABLED_STATES = ("measuring", "stopping")
ATTENTION_LABELS = ("집중", "집중하지않음", "졸음")
POSTURE_LABELS = ("바른 자세", "구부정함", "엎드림", "기울어짐")
OCR_CAMERA_STATES = ("previewing", "preview_stopping", "capturing")
PREVIEW_LEASE = 12.0


class ConsoleError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class CameraError(RuntimeError):
    pass


class Backend:
    """Use the Pi's existing credentials, keeping them on the server."""

    def _client(self):
        from pi_backend import BackendClient

        client = BackendClient()
        address = urlsplit(client.base_url)
        if (address.scheme != "https" or not address.hostname or address.username is not None
                or address.path not in ("", "/") or address.query or address.fragment):
            raise ValueError("Expected an HTTPS backend origin")
        return client

    def students(self):
        rows = self._client()._request("GET", "/api/students/academy/students")
        if not isinstance(rows, list):
            raise ValueError("Unexpected academy student list")
        return [{"id": row["studentId"], "name": row["name"]}
                for row in rows if type(row.get("studentId")) is int and row["studentId"] > 0]

    def save_attention(self, record):
        # The legacy Pi client omits the API's submissionId for camera activities.
        return self._client()._request(
            "POST", "/api/activities",
            body=json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        )

    def save_ocr(self, record):
        return self._client().save_ocr_result(
            record["studentId"], record["subject"], record["submissionId"],
            record["totalQuestions"], record["correctCount"], record["questions"],
        )


class Camera:
    def __init__(self, index):
        import cv2

        self.cv2 = cv2
        self.capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.estimator = None
        self.pose_estimator = None
        self.pose = None
        if not self.capture.isOpened():
            self.capture.release()
            raise CameraError("Cannot open the camera")

    def _frame(self):
        ok, frame = self.capture.read()
        if not ok:
            raise CameraError("Cannot read a camera frame")
        return frame

    def _jpeg(self, frame, quality):
        ok, jpeg = self.cv2.imencode(".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise CameraError("Cannot encode a camera frame")
        return jpeg.tobytes()

    def photo(self):
        return self._jpeg(self._frame(), 92)

    def read(self, sample):
        frame = self._frame()
        label = None
        pose_label = None
        forward_head = None
        if sample:
            if self.estimator is None:
                from rpi.live_attention import AttentionEstimator
                from rpi.pi_main import try_load_pose_estimator
                from rpi.posture_session import PostureSession

                self.estimator = AttentionEstimator()
                self.pose_estimator = try_load_pose_estimator()
                if self.pose_estimator:
                    self.pose = PostureSession("CAMERA", self.pose_estimator.path.stem)
            result = self.estimator.estimate(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY))
            label = result[0] if result else "얼굴 미검출"
            if self.pose_estimator:
                try:
                    from rpi.local_console.posture import forward_head_warning

                    rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
                    people = self.pose_estimator.infer(rgb)
                    pose_label = self.pose.add(people, frame.shape[:2])
                    if len(people) == 1:
                        forward_head = forward_head_warning(people[0], frame.shape[:2])
                except Exception:
                    self.pose_estimator.close()
                    self.pose_estimator = None
        return self._jpeg(frame, 75), label, pose_label, forward_head

    def close(self):
        try:
            self.capture.release()
        finally:
            if self.pose_estimator:
                self.pose_estimator.close()


@dataclass
class Measurement:
    student_id: int
    subject: str
    started: float = field(default_factory=time.time)
    elapsed: float = 0.0
    counts: Counter = field(default_factory=Counter)
    no_face_count: int = 0
    posture_counts: Counter = field(default_factory=Counter)
    forward_head_count: int = 0
    previous_forward_head: bool | None = None
    end_clock: float | None = None
    understanding: int | None = None


def decode_image(value):
    if not isinstance(value, str):
        raise ConsoleError("지원하는 JPG 또는 PNG 학습지 파일이 필요합니다.")
    if value.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
        value = value.split(",", 1)[1]
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ConsoleError("이미지 형식이 올바르지 않습니다.") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ConsoleError("학습지 이미지 크기는 최대 6MB입니다.")
    return raw


def validate_regions(regions, width, height):
    if not isinstance(regions, list) or not 1 <= len(regions) <= 1000:
        raise ConsoleError("템플릿에는 1~1000개의 문항이 필요합니다.")
    seen = set()
    for region in regions:
        if not isinstance(region, dict):
            raise ConsoleError("템플릿 문항 형식이 올바르지 않습니다.")
        question_id = region.get("question_id")
        bbox = region.get("bbox")
        expected = region.get("expected")
        if (not isinstance(question_id, str) or not question_id.strip()
                or len(question_id) > 255 or question_id in seen
                or not isinstance(expected, str) or len(expected) > 10000
                or not isinstance(bbox, list) or len(bbox) != 4
                or any(type(value) is not int for value in bbox)):
            raise ConsoleError("템플릿 문항 ID·정답·좌표를 확인해 주세요.")
        x0, y0, x1, y1 = bbox
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ConsoleError("문항 좌표가 이미지 범위를 벗어났습니다. 선택한 템플릿을 확인해 주세요.")
        if x1 - x0 > 128 * (y1 - y0):
            raise ConsoleError("너무 가로로 긴 답안 영역이 있습니다. 템플릿 좌표를 확인해 주세요.")
        seen.add(question_id)


def grade(raw, regions, reference_size=None):
    from PIL import Image, UnidentifiedImageError
    from ocr.grading import GradingReport, grade_worksheet
    from ocr.inference import OCRRecognizer

    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ConsoleError("학습지 이미지가 너무 큽니다.")
            if reference_size is not None:
                width, height = reference_size
                validate_regions(regions, width, height)
                scale_x, scale_y = image.width / width, image.height / height
                if abs(scale_x / scale_y - 1) > 0.01:
                    raise ConsoleError("촬영 비율이 템플릿과 다릅니다. 촬영 방향과 구도를 확인해 주세요.")
                adjusted = []
                for region in regions:
                    x0, y0, x1, y1 = region["bbox"]
                    bbox = [round(x0 * scale_x), round(y0 * scale_y), round(x1 * scale_x), round(y1 * scale_y)]
                    adjusted.append({**region, "bbox": bbox})
                regions = adjusted
            validate_regions(regions, image.width, image.height)
            image.load()
            recognizer = OCRRecognizer(trim=True)
            report = GradingReport()
            for index in range(0, len(regions), 16):
                batch = grade_worksheet(image, regions[index:index + 16], recognizer)
                report.results.extend(batch.results)
            return report.to_dict()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ConsoleError("학습지 JPG 또는 PNG 파일을 열 수 없습니다.") from None


def saved_id(result, submission_id):
    record_id = result.get("id") if isinstance(result, dict) else None
    if type(record_id) is not int or record_id <= 0 or result.get("submissionId") != submission_id:
        raise ValueError("The backend did not acknowledge this submission")
    return record_id


class Console:
    def __init__(self, templates, camera_index=0, backend=None, camera_factory=Camera, grader=grade, *, demo=False):
        self.templates = templates
        self.camera_index = camera_index
        self.backend = backend or Backend()
        self.camera_factory = camera_factory
        self.grader = grader
        self.demo = demo
        self.lock = threading.Lock()
        self.attention = {}
        self._reset_attention()
        self.ocr = {"state": "idle", "message": "", "canRetry": False, "score": 0, "total": 0,
                    "previewReady": False, "captureId": None}
        self.measurement = None
        self.stop_event = None
        self.jpeg = None
        self.pending_attention = None
        self.pending_ocr = None
        self.ocr_jpeg = None
        self.ocr_photo = None
        self.ocr_camera_done = None
        self.ocr_preview_deadline = 0.0

    def _reset_attention(self):
        self.attention = {"state": "idle", "message": "", "canRetry": False,
                          "focusedRatio": 0, "drowsyRatio": 0, "unfocusedRatio": 0,
                          "sampleCount": 0, "noFaceCount": 0, "latestLabel": None, "elapsedSeconds": 0,
                          "previewReady": False, "uprightRatio": None, "postureSampleCount": 0,
                          "forwardHeadCount": None, "concentrationScore": None,
                          "understandingScore": None, "studentId": None, "subject": None}

    def students(self):
        try:
            return self.backend.students()
        except Exception:
            raise ConsoleError("학원 학생 목록을 불러오지 못했습니다. Pi의 서버 로그인 설정을 확인해 주세요.", 502) from None

    def _selection(self, data):
        student_id = data.get("studentId")
        subject = data.get("subject")
        if type(student_id) is not int or not 1 <= student_id <= 9223372036854775807:
            raise ConsoleError("학생을 선택해 주세요.")
        if not isinstance(subject, str) or not 1 <= len(subject.strip()) <= 255:
            raise ConsoleError("과목을 선택해 주세요.")
        if not any(row["id"] == student_id for row in self.students()):
            raise ConsoleError("소속 학원의 학생만 선택할 수 있습니다.", 403)
        return student_id, subject.strip()

    def _read_template(self, template_id):
        if not isinstance(template_id, str) or not TEMPLATE_ID.fullmatch(template_id):
            raise ConsoleError("학습지 템플릿을 선택해 주세요.")
        path = self.templates / (template_id + ".json")
        try:
            if path.is_symlink() or path.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Invalid template")
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            name = data.get("name") if isinstance(data, dict) else None
            regions = data.get("questions") if isinstance(data, dict) else data
            size = data.get("imageSize") if isinstance(data, dict) else None
            if not isinstance(regions, list) or not regions:
                raise ValueError("Missing questions")
            if size is not None and (not isinstance(size, list) or len(size) != 2
                    or any(type(dim) is not int or not 1 <= dim <= MAX_IMAGE_PIXELS for dim in size)
                    or size[0] * size[1] > MAX_IMAGE_PIXELS):
                raise ValueError("Invalid reference image size")
            return name if isinstance(name, str) and name.strip() else template_id, regions, size
        except (OSError, UnicodeError, ValueError):
            raise ConsoleError("선택한 템플릿의 문항 파일을 읽을 수 없습니다.") from None

    def list_templates(self):
        result = []
        for path in sorted(self.templates.glob("*.json")):
            try:
                name, _, _ = self._read_template(path.stem)
            except ConsoleError:
                continue
            result.append({"id": path.stem, "name": name})
        return result

    def status(self):
        with self.lock:
            return {"attention": self.attention.copy(), "ocr": self.ocr.copy(), "demoMode": self.demo}

    def preview(self):
        with self.lock:
            return self.jpeg if self.attention["state"] == "measuring" else None

    def start_attention(self, data):
        student_id, subject = self._selection(data)
        with self.lock:
            if self.attention["state"] in (*ENABLED_STATES, "awaiting_understanding", "saving"):
                raise ConsoleError("진행 중인 측정을 먼저 마쳐 주세요.", 409)
            if self.pending_attention is not None:
                raise ConsoleError("이전 측정 결과를 먼저 다시 저장해 주세요.", 409)
            self._require_camera_free()
            self._reset_attention()
            self.measurement = Measurement(student_id, subject)
            self._begin_measurement()
            return self.attention.copy()

    @staticmethod
    def _understanding(data, *, required=False):
        if "understandingScore" not in data and not required:
            return None
        score = data.get("understandingScore")
        if type(score) is not int or not 1 <= score <= 5:
            raise ConsoleError("이해도 별점 1~5점을 선택해 주세요.")
        return score

    def _require_camera_free(self):
        if self.ocr["state"] in OCR_CAMERA_STATES:
            raise ConsoleError("학습지 카메라를 닫은 뒤 측정을 시작해 주세요.", 409)

    def _begin_measurement(self):
        measurement = self.measurement
        measurement.end_clock = None
        self.stop_event = threading.Event()
        self.jpeg = None
        self.attention.update(state="measuring", message="카메라를 준비하고 있습니다.", previewReady=False,
                              studentId=measurement.student_id, subject=measurement.subject)
        threading.Thread(target=self._measure, args=(measurement, self.stop_event), daemon=True).start()

    def stop_attention(self, data):
        understanding = self._understanding(data)
        with self.lock:
            if self.attention["state"] != "measuring":
                raise ConsoleError("종료할 측정이 없습니다.", 409)
            self.measurement.understanding = understanding
            self.measurement.end_clock = time.monotonic()
            self.attention.update(state="stopping", previewReady=False, message="측정을 종료하고 있습니다.")
            self.jpeg = None
            self.stop_event.set()
            return self.attention.copy()

    def resume_attention(self, _data):
        with self.lock:
            if self.attention["state"] != "awaiting_understanding":
                raise ConsoleError("계속할 측정이 없습니다.", 409)
            if self.measurement.elapsed >= 86400:
                raise ConsoleError("측정이 최대 24시간에 도달했습니다. 이해도를 선택해 저장해 주세요.", 409)
            self._require_camera_free()
            self._begin_measurement()
            return self.attention.copy()

    def _refresh_measurement(self, measurement, elapsed):
        from rpi.pi_main import _to_stars

        counts = measurement.counts
        total = sum(counts.values())
        posture = measurement.posture_counts
        known_posture = sum(posture.values())
        focused = counts["집중"] / total if total else 0
        self.attention.update(
            elapsedSeconds=int(elapsed), sampleCount=total, noFaceCount=measurement.no_face_count,
            focusedRatio=focused, drowsyRatio=counts["졸음"] / total if total else 0,
            unfocusedRatio=counts["집중하지않음"] / total if total else 0,
            concentrationScore=_to_stars(focused) if total else None,
            uprightRatio=posture["바른 자세"] / known_posture if known_posture else None,
            postureSampleCount=known_posture,
            forwardHeadCount=(measurement.forward_head_count if measurement.previous_forward_head is not None else None),
        )

    def _measure(self, measurement, stop):
        clock = time.monotonic()
        camera = None
        problem = None
        next_sample = 0
        try:
            if not stop.is_set():
                camera = self.camera_factory(self.camera_index)
            while not stop.is_set() and measurement.elapsed + time.monotonic() - clock < 86400:
                now = time.monotonic()
                sample = now >= next_sample
                jpeg, label, pose_label, *cues = camera.read(sample)
                forward_head = cues[0] if cues else None
                with self.lock:
                    if stop.is_set():
                        break
                    self.jpeg = jpeg
                    self.attention.update(previewReady=True, message="측정 중입니다.")
                    if sample:
                        next_sample = now + 1
                        self.attention["latestLabel"] = label
                        if label in ATTENTION_LABELS:
                            measurement.counts[label] += 1
                        elif label == "얼굴 미검출":
                            measurement.no_face_count += 1
                        if pose_label in POSTURE_LABELS:
                            measurement.posture_counts[pose_label] += 1
                        if forward_head is not None:
                            if forward_head and not measurement.previous_forward_head:
                                measurement.forward_head_count += 1
                            measurement.previous_forward_head = forward_head
                    self._refresh_measurement(measurement, measurement.elapsed + now - clock)
                stop.wait(0.18)
        except Exception as error:
            problem = "camera_error" if camera is None or isinstance(error, (CameraError, OSError)) else "error"
        finally:
            if camera is not None:
                try:
                    camera.close()
                except Exception:
                    problem = problem or "camera_error"
        with self.lock:
            self.jpeg = None
            self.attention["previewReady"] = False
            elapsed = (measurement.end_clock if measurement.end_clock is not None else time.monotonic()) - clock
            measurement.elapsed = min(86400, measurement.elapsed + max(0.0, elapsed))
            self._refresh_measurement(measurement, measurement.elapsed)
            if problem:
                message = ("USB 카메라를 열 수 없습니다. 연결 상태를 확인해 주세요." if problem == "camera_error"
                           else "집중도 분석을 실행하지 못했습니다. 모델 상태를 확인해 주세요.")
                self.attention.update(state=problem, message=message)
                self.measurement = None
                return
            if not measurement.counts:
                self.attention.update(state="no_samples", message="얼굴이 감지된 표본이 없어 저장할 결과가 없습니다.")
                self.measurement = None
                return
            if measurement.understanding is None:
                self.attention.update(state="awaiting_understanding",
                                      message="이해도를 선택해 측정 결과를 저장해 주세요.")
                return
            record = self._prepare_attention_record(measurement.understanding)
        self._save("attention", record)

    def _prepare_attention_record(self, understanding):
        measurement = self.measurement
        started = time.localtime(measurement.started)
        record = {
            "studentId": measurement.student_id, "subject": measurement.subject, "submissionId": uuid.uuid4().hex,
            "studyDate": time.strftime("%Y-%m-%d", started), "studyStartTime": time.strftime("%H:%M:%S", started),
            "studyDurationMinutes": min(1440, max(1, round(measurement.elapsed / 60))),
            "understandingScore": understanding, "concentrationScore": self.attention["concentrationScore"],
            "measurementSource": "CAMERA", "focusedRatio": self.attention["focusedRatio"],
            "drowsyRatio": self.attention["drowsyRatio"],
        }
        self.attention.update(state="saving", understandingScore=understanding, message="측정 결과를 저장하고 있습니다.")
        self.pending_attention = record
        self.measurement = None
        return record

    def complete_attention(self, data):
        understanding = self._understanding(data, required=True)
        with self.lock:
            if self.attention["state"] != "awaiting_understanding":
                if (self.attention["state"] in ("saving", "saved", "unsaved")
                        and self.attention["understandingScore"] == understanding):
                    return self.attention.copy()
                raise ConsoleError("저장할 측정 결과가 없습니다.", 409)
            record = self._prepare_attention_record(understanding)
        return self._save("attention", record)

    def _check_ocr_camera(self):
        if self.attention["state"] in ENABLED_STATES:
            raise ConsoleError("집중도 측정을 마친 뒤 학습지 카메라를 켜 주세요.", 409)
        if self.ocr["state"] in ("preview_stopping", "grading"):
            raise ConsoleError("진행 중인 학습지 작업이 끝날 때까지 기다려 주세요.", 409)
        if self.pending_ocr is not None:
            raise ConsoleError("이전 채점 결과를 먼저 다시 저장해 주세요.", 409)

    def _begin_ocr_camera(self, state):
        self.ocr_jpeg = self.ocr_photo = None
        self.ocr = {"state": state, "message": "카메라를 준비하고 있습니다.", "canRetry": False,
                    "score": 0, "total": 0, "previewReady": False, "captureId": None}
        self.ocr_preview_deadline = time.monotonic() + PREVIEW_LEASE
        self.ocr_camera_done = threading.Event()
        threading.Thread(target=self._run_ocr_camera, args=(self.ocr_camera_done,), daemon=True).start()

    def start_ocr_preview(self, _data):
        with self.lock:
            self._check_ocr_camera()
            if self.ocr["state"] == "capturing":
                raise ConsoleError("학습지 촬영이 진행 중입니다.", 409)
            if self.ocr["state"] != "previewing":
                self._begin_ocr_camera("previewing")
            return self.ocr.copy()

    def stop_ocr_preview(self, _data):
        with self.lock:
            if self.ocr["state"] == "previewing":
                self.ocr_jpeg = None
                self.ocr.update(state="preview_stopping", previewReady=False, message="")
            return self.ocr.copy()

    def ocr_preview(self):
        with self.lock:
            if self.ocr["state"] != "previewing":
                return None
            self.ocr_preview_deadline = time.monotonic() + PREVIEW_LEASE
            return self.ocr_jpeg

    def get_ocr_photo(self, capture_id=None):
        with self.lock:
            if capture_id is not None and capture_id == self.ocr["captureId"]:
                return self.ocr_photo
            return None

    def capture_ocr(self, _data):
        with self.lock:
            self._check_ocr_camera()
            if self.ocr["state"] == "previewing":
                self.ocr_jpeg = None
                self.ocr.update(state="capturing", previewReady=False, message="학습지를 촬영하고 있습니다.")
            elif self.ocr["state"] != "capturing":
                self._begin_ocr_camera("capturing")
            done = self.ocr_camera_done
        done.wait(3.0)
        with self.lock:
            return self.ocr.copy()

    def _run_ocr_camera(self, done):
        camera = None
        photo = None
        failed = False
        try:
            with self.lock:
                active = self.ocr["state"] in ("capturing", "previewing")
            if active:
                camera = self.camera_factory(self.camera_index)
            while camera is not None:
                with self.lock:
                    state = self.ocr["state"]
                    if state == "preview_stopping":
                        break
                    if state == "previewing" and time.monotonic() >= self.ocr_preview_deadline:
                        self.ocr.update(state="preview_stopping", previewReady=False, message="")
                        break
                jpeg = camera.photo()
                if not jpeg or len(jpeg) > MAX_IMAGE_BYTES:
                    raise CameraError("Invalid worksheet photo")
                with self.lock:
                    state = self.ocr["state"]
                    if state == "capturing":
                        photo = jpeg
                        break
                    if state == "previewing":
                        self.ocr_jpeg = jpeg
                        self.ocr.update(previewReady=True, message="학습지를 가이드에 맞춰 주세요.")
                time.sleep(0.18)
        except Exception:
            failed = True
        finally:
            if camera is not None:
                try:
                    camera.close()
                except Exception:
                    failed = True
            with self.lock:
                self.ocr_jpeg = None
                self.ocr["previewReady"] = False
                if failed and self.ocr["state"] != "preview_stopping":
                    self.ocr.update(state="camera_error", message="USB 카메라를 열 수 없습니다. 연결 상태를 확인해 주세요.")
                elif photo:
                    self.ocr_photo = photo
                    self.ocr.update(state="captured", captureId=uuid.uuid4().hex, message="촬영한 학습지를 확인해 주세요.")
                else:
                    self.ocr.update(state="idle", message="")
                done.set()

    def grade_ocr(self, data):
        _, regions, reference_size = self._read_template(data.get("templateId"))
        if "image" in data and not self.demo:
            raise ConsoleError("이 콘솔에서는 Pi 카메라로 촬영한 학습지만 채점할 수 있습니다.")
        demo_image = decode_image(data["image"]) if "image" in data else None
        student_id, subject = self._selection(data)
        with self.lock:
            if self.ocr["state"] == "grading":
                raise ConsoleError("학습지 채점이 이미 진행 중입니다.", 409)
            if self.pending_ocr is not None:
                raise ConsoleError("이전 채점 결과를 먼저 다시 저장해 주세요.", 409)
            if self.ocr["state"] in OCR_CAMERA_STATES:
                raise ConsoleError("학습지 촬영을 먼저 마쳐 주세요.", 409)
            capture_id = self.ocr["captureId"]
            if demo_image is None:
                if self.ocr_photo is None:
                    raise ConsoleError("채점 전에 학습지를 촬영해 주세요.")
                if data.get("captureId") != capture_id:
                    raise ConsoleError("촬영한 사진이 바뀌었습니다. 현재 사진을 확인해 주세요.", 409)
                if self.ocr["state"] == "saved":
                    raise ConsoleError("이미 저장한 사진입니다. 새로 촬영해 주세요.", 409)
            else:
                self.ocr_photo = None
                capture_id = None
            raw = demo_image if demo_image is not None else self.ocr_photo
            self.ocr = {"state": "grading", "canRetry": False, "score": 0, "total": 0,
                        "message": "학습지를 채점하고 있습니다.", "previewReady": False, "captureId": capture_id}
        try:
            report = self.grader(raw, regions) if reference_size is None else self.grader(raw, regions, reference_size)
            metadata = {row["question_id"]: row for row in regions}
            questions = [
                {"questionId": row["question_id"], "expectedAnswer": row["expected"],
                 "recognizedText": row["recognized"], "correct": row["is_correct"],
                 "similarity": row["similarity"],
                 "conceptTag": metadata[row["question_id"]].get("concept_tag") or subject,
                 "errorType": metadata[row["question_id"]].get("error_type")}
                for row in report["questions"]
            ]
            if not questions:
                raise ConsoleError("채점한 문항이 없습니다.")
            record = {"studentId": student_id, "subject": subject, "submissionId": uuid.uuid4().hex,
                      "totalQuestions": report["total"], "correctCount": report["score"], "questions": questions}
            with self.lock:
                self.ocr.update(report, captureId=None)
                self.ocr_photo = None
                self.pending_ocr = record
        except ConsoleError as error:
            with self.lock:
                self.ocr.update(state="error", message=str(error))
            raise
        except Exception:
            message = "학습지 채점에 실패했습니다. Pi의 OCR 모델과 템플릿을 확인해 주세요."
            with self.lock:
                self.ocr.update(state="error", message=message)
            raise ConsoleError(message, 500) from None
        return self._save("ocr", record)

    def _save(self, kind, record):
        try:
            if kind == "attention":
                result = self.backend.save_attention(record)
            else:
                result = self.backend.save_ocr(record)
                if not isinstance(result, dict) or result.get("studentId") != record["studentId"]:
                    raise ValueError("The backend acknowledged a different student")
            record_id = saved_id(result, record["submissionId"])
        except Exception:
            with self.lock:
                state = getattr(self, kind)
                state.update(state="unsaved", canRetry=True, message="서버에 저장하지 못했습니다. 연결을 확인한 후 다시 저장해 주세요.")
                return state.copy()
        with self.lock:
            setattr(self, "pending_" + kind, None)
            state = getattr(self, kind)
            state.update(state="saved", canRetry=False, recordId=record_id, message="저장 완료")
            return state.copy()

    def _retry(self, kind, working):
        with self.lock:
            state = getattr(self, kind)
            record = getattr(self, "pending_" + kind)
            if state["state"] != "unsaved" or record is None:
                raise ConsoleError("다시 저장할 결과가 없습니다.", 409)
            state.update(state=working, canRetry=False, message="서버에 다시 저장하고 있습니다.")
        return self._save(kind, record)

    def retry_attention(self, _data):
        return self._retry("attention", "saving")

    def retry_ocr(self, _data):
        return self._retry("ocr", "grading")
