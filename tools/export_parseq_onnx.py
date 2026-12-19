"""PARSeq 글자 인식 모델의 가중치를 ONNX 파일로 바꾼다.

분석기는 ONNX 파일만 쓴다. 이 도구는 모델을 준비할 때 한 번만 돌리며
PyTorch가 필요하다. 분석기의 실행 환경(.venv)에는 PyTorch를 넣지
않으므로 따로 만든 환경에서 돌린다. docs/pipeline.md의 "등번호 모델
준비" 참고.

  python tools/export_parseq_onnx.py --parseq-dir <PARSeq 코드 폴더> \
    --weights <가중치 파일> --out models/parseq.onnx

- PARSeq 코드: https://github.com/baudm/parseq (Apache-2.0)
- 가중치 파일은 믿을 수 없는 입력으로 다룬다. 값만 읽는 방식
  (weights_only)으로만 열고, 그렇게 열리지 않는 파일은 받지 않는다.
- 등번호는 길어야 두 자리라 글자 수를 3으로 줄여 내보낸다. 그만큼
  빠르다.
- 글자표는 ONNX 파일 안(metadata의 charset)에 적어 둔다.
"""

import argparse
import sys
from pathlib import Path

CHARSET_94 = (
  "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
  "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)
IMG_SIZE = (32, 128)  # 높이, 너비
MAX_LABEL_LENGTH = 25


def load_state(path):
  """가중치 파일에서 (가중치, 글자표)를 읽는다.

  값만 읽는 방식(weights_only)으로만 연다. 이 방식으로 열리지 않는
  파일(학습기 상태가 함께 든 파일 등)은 받지 않는다.
  """
  import torch

  loaded = torch.load(path, map_location="cpu", weights_only=True)
  if "state_dict" not in loaded:
    return loaded, CHARSET_94
  charset = loaded.get("hyper_parameters", {}).get(
    "charset_train", CHARSET_94
  )
  state = {
    # 학습용 포장(model. 접두어)을 벗긴다.
    key.removeprefix("model."): value
    for key, value in loaded["state_dict"].items()
  }
  return state, charset


def build(parseq_dir, state, charset, max_length):
  import torch
  from torch import nn

  sys.path.insert(0, str(parseq_dir))
  from strhub.data.utils import Tokenizer
  from strhub.models.parseq.model import PARSeq

  tokenizer = Tokenizer(charset)
  model = PARSeq(
    num_tokens=len(tokenizer), max_label_length=MAX_LABEL_LENGTH,
    img_size=IMG_SIZE, patch_size=(4, 8), embed_dim=384,
    enc_num_heads=6, enc_mlp_ratio=4, enc_depth=12,
    dec_num_heads=12, dec_mlp_ratio=4, dec_depth=1,
    decode_ar=True, refine_iters=1, dropout=0.1,
  )
  model.load_state_dict(state, strict=True)
  model.eval()

  steps = max_length + 1  # 끝 표시 자리까지
  causal = torch.triu(torch.ones(steps, steps, dtype=torch.bool), 1)
  # 다듬기 단계의 가림: 자기 자리만 가리고 앞뒤 글자는 모두 본다.
  cloze = causal & ~torch.triu(torch.ones(steps, steps, dtype=torch.bool), 2)

  class Wrapper(nn.Module):
    """이미지 묶음 → 글자 자리별 로짓.

    PARSeq.forward와 같은 계산이다(한 글자씩 읽고 한 번 다듬는다).
    ONNX로 옮겨지지 않는 제자리 대입을 빼고 다시 적었다.
    """

    def __init__(self):
      super().__init__()
      self.model = model

    def forward(self, images):
      net = self.model
      memory = net.encode(images)
      queries = net.pos_queries[:, :steps].expand(images.shape[0], -1, -1)
      bos = torch.full(
        (images.shape[0], 1), tokenizer.bos_id, dtype=torch.long
      )
      tokens, logits = [bos], []
      for i in range(steps):
        j = i + 1
        out = net.decode(
          torch.cat(tokens, dim=1), memory, causal[:j, :j],
          tgt_query=queries[:, i:j], tgt_query_mask=causal[i:j, :j],
        )
        step_logits = net.head(out)
        logits.append(step_logits)
        tokens.append(step_logits.argmax(-1))
      logits = torch.cat(logits, dim=1)
      for _ in range(net.refine_iters):
        context = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
        padding = (context == tokenizer.eos_id).int().cumsum(-1) > 0
        out = net.decode(
          context, memory, causal, padding, queries, cloze
        )
        logits = net.head(out)
      return logits

    def reference(self, images):
      """원래 코드의 계산. 위 계산이 같은지 견줄 때 쓴다."""
      return self.model(tokenizer, images, max_length=max_length)

  return Wrapper().eval(), torch


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--parseq-dir", required=True, type=Path)
  parser.add_argument("--weights", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--max-length", type=int, default=3)
  parser.add_argument(
    "--license", default="", help="ONNX 파일에 적어 둘 가중치 이용조건"
  )
  args = parser.parse_args(argv)

  state, charset = load_state(args.weights)
  wrapper, torch = build(args.parseq_dir, state, charset, args.max_length)
  sample = torch.rand(2, 3, *IMG_SIZE)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(
    wrapper, sample, str(args.out), input_names=["images"],
    output_names=["logits"], opset_version=17, dynamo=False,
    dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
  )

  import onnx

  exported = onnx.load(str(args.out))
  for key, value in (
    ("charset", charset), ("max_length", str(args.max_length)),
    ("license", args.license),
  ):
    entry = exported.metadata_props.add()
    entry.key, entry.value = key, value
  onnx.save(exported, str(args.out))

  # 바꾼 파일이 원래 모델과 같은 값을 내는지 확인한다.
  import numpy as np
  import onnxruntime

  session = onnxruntime.InferenceSession(
    str(args.out), providers=["CPUExecutionProvider"]
  )
  worst = 0.0
  for batch in (1, 2, 5):
    images = torch.rand(batch, 3, *IMG_SIZE)
    with torch.no_grad():
      expected = wrapper.reference(images).numpy()
    got = session.run(None, {"images": images.numpy()})[0]
    worst = max(worst, float(np.abs(expected - got).max()))
  print(f"{args.out}: 글자표 {len(charset)}자, 원래 모델과의 차이 {worst:.5f}")
  return 0 if worst < 1e-2 else 1


if __name__ == "__main__":
  sys.exit(main())
