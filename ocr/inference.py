"""학습된 CRNN 체크포인트로 crop 이미지 → 텍스트 인식. Pi5/개발PC 공용."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ocr.decode import greedy_decode
from ocr.model import CRNN

TARGET_HEIGHT = 32
# 카메라 변형(흐림·저해상도 중심)을 섞어 3 epoch 추가 학습한 모델. 검증 전체 성능은 같고
# (CER 0.1266 → 0.1266) 흐림 강 0.26 → 0.64, 글자 높이 10px 0.33 → 0.57 등 촬영 변형에 강하다
# (eval/ocr_eval_trim.json → eval/ocr_eval_aug_trim.json). 파일이 없으면 기존 모델을 쓴다.
_AUG_CKPT = Path(__file__).parent / "ocr_model_aug.pt"
DEFAULT_CKPT = _AUG_CKPT if _AUG_CKPT.exists() else Path(__file__).parent / "ocr_model.pt"


def trim_to_ink(img: Image.Image, margin_ratio: float = 0.08) -> Image.Image:
    """글씨가 있는 영역만 남기고 빈 여백을 잘라 낸다.

    학습 crop은 라벨 bbox라 글씨에 딱 맞는데, 워크시트 답 칸(bbox)은 보통 글씨보다 넓다.
    여백이 있으면 높이 32로 줄일 때 글씨가 작아져, 여백 30%에서 채점 정답 인정률이
    0.87 → 0.47로 떨어졌다(ocr/eval_ocr.py). 배경 밝기(상위 90%)와 가장 어두운 획(하위 2%)의
    중간보다 어두운 픽셀을 글씨로 보고, 그 범위에 여유(글씨 높이의 margin_ratio)를 둔다.
    대비가 거의 없으면(빈 칸) 그대로 돌려준다.
    """
    gray = img.convert("L")
    a = np.asarray(gray, dtype=np.float32)
    bg, dark = np.percentile(a, 90), np.percentile(a, 2)
    if bg - dark < 30:
        return gray
    ink = a < bg - 0.5 * (bg - dark)
    rows = np.where(ink.sum(axis=1) >= 2)[0]
    cols = np.where(ink.sum(axis=0) >= 2)[0]
    if len(rows) == 0 or len(cols) == 0:
        return gray
    m = max(1, round((rows[-1] - rows[0] + 1) * margin_ratio))
    box = (max(0, cols[0] - m), max(0, rows[0] - m),
           min(gray.width, cols[-1] + 1 + m), min(gray.height, rows[-1] + 1 + m))
    return gray.crop(box)


class OCRRecognizer:
    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, device: str | None = None, trim: bool = False):
        self.trim = trim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.chars = ckpt["chars"]
        self.idx2char = {i + 1: c for i, c in enumerate(self.chars)}  # 0은 blank

        self.model = CRNN(num_classes=len(self.chars) + 1).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

    def _preprocess(self, img: Image.Image) -> torch.Tensor | None:
        gray = img.convert("L")
        minimum, maximum = gray.getextrema()
        if minimum == maximum:
            return None
        img = trim_to_ink(gray) if self.trim else gray
        new_w = max(1, round(img.width * TARGET_HEIGHT / img.height))
        img = img.resize((new_w, TARGET_HEIGHT), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

    @torch.no_grad()
    def recognize(self, img: Image.Image | Path | str) -> str:
        if isinstance(img, Image.Image):
            tensor = self._preprocess(img)
        else:
            with Image.open(img) as source:
                tensor = self._preprocess(source)
        if tensor is None:
            return ""
        tensor = tensor.unsqueeze(0).to(self.device)  # (1,1,H,W)
        out = self.model(tensor)  # (T,1,C)
        log_probs = out.log_softmax(2)
        input_length = torch.tensor([out.shape[0]])
        return greedy_decode(log_probs.cpu(), input_length, self.idx2char)[0]

    @torch.no_grad()
    def recognize_batch(self, imgs: list[Image.Image]) -> list[str]:
        """가변폭 이미지들을 배치 패딩해서 한 번에 추론."""
        results = [""] * len(imgs)
        inputs = []
        for index, image in enumerate(imgs):
            tensor = self._preprocess(image)
            if tensor is not None:
                inputs.append((index, tensor))
        if not inputs:
            return results
        max_w = max(tensor.shape[2] for _, tensor in inputs)
        batch = torch.zeros(len(inputs), 1, TARGET_HEIGHT, max_w)
        widths = []
        for i, (_, t) in enumerate(inputs):
            batch[i, :, :, :t.shape[2]] = t
            widths.append(t.shape[2])
        batch = batch.to(self.device)

        out = self.model(batch)  # (T,B,C)
        log_probs = out.log_softmax(2)
        input_lengths = torch.tensor([CRNN.output_length(w) for w in widths])
        decoded = greedy_decode(log_probs.cpu(), input_lengths, self.idx2char)
        for (index, _), text in zip(inputs, decoded):
            results[index] = text
        return results
