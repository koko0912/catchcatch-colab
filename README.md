# catchcatch Colab 파이프라인

AI City 2026 Track 1 baseline([GaugeAlign](https://github.com/HyperbolicCurve/GaugeAlign-AICity2026), 동결된 NVIDIA Sparse4D)을
Google Colab GPU 1장에서 돌리기 위한 스크립트와 노트북입니다.

이 저장소에는 **우리 스크립트만** 있습니다. 코드, 가중치, 데이터는 실행할 때 원 배포처에서 받습니다.

## 시작하기

1. [데이터셋 페이지](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces)에서 본인 계정으로 이용 조건에 동의하고, Hugging Face 토큰(read)을 만듭니다.
2. Colab에서 노트북을 엽니다: `https://colab.research.google.com/github/koko0912/catchcatch-colab/blob/main/colab/00_setup_smoke.ipynb`
3. GPU 런타임을 선택하고, **보안 비밀**에 `HF_TOKEN`을 추가합니다. (NGC 키는 필요 없습니다.)
4. 위에서부터 차례로 실행합니다.
5. 스모크 테스트가 **PASS**면 `colab/01_run_scenes.ipynb`로 넘어갑니다.

## 세션이 끝나도 남는 것

| 대상 | 위치 (Drive) | 다음 세션 |
|---|---|---|
| 결과 | `MyDrive/catchcatch_out/` | 끝난 조각은 건너뜀 |
| 데이터 | `MyDrive/catchcatch_cache/data/` | Hugging Face 대신 여기서 복사 |
| 가중치 | `MyDrive/sparse4d_rn50_v2.2/` | NGC 대신 여기서 복사 |
| 환경(패키지, CUDA 모듈) | 저장 안 함 | 세션마다 다시 구성 |

- 용량: eval 11.2 GB + val 5.5 GB + 가중치 0.6 GB = 약 17.3 GB. 무료 Drive 15 GB에는 다 들어가지 않습니다.
  자리가 없으면 경고를 내고 저장 없이 계속 실행합니다.
- 코드를 업데이트해도 위 폴더는 저장소 밖이라 지워지지 않습니다. 단, 노트북이 바뀌었으면 GitHub 링크로 다시 여세요.
- **추론 방식이 바뀐 업데이트** 뒤에는 `OUT_DIR`를 새 폴더로 바꾸세요. 끝난 조각은 건너뛰기 때문에 옛 결과가 섞입니다.

## 구성

| 파일 | 역할 |
|---|---|
| `colab/00_setup_smoke.ipynb` | 환경 구성 → Warehouse_022 150프레임 → 논문 DetA 42.16과 비교 |
| `colab/01_run_scenes.ipynb` | 장면 목록 실행, 속도 실측, 채점 |
| `scripts/colab_setup.sh` | GaugeAlign(커밋 고정) + NVIDIA TAO 7.0.1 + 패치 + 패키지 + CUDA 모듈 빌드 |
| `scripts/fetch_data.py` | 장면별 영상 + calibration + GT만 다운로드 (depth 2.4 TB 제외). `--dry-run`으로 용량 확인 |
| `scripts/fetch_weights.sh` | NGC `sparse4d_rn50:trainable_v2.2` 3개 파일 + 크기 검사 |
| `scripts/run_scene.sh` | 장면 1개: 전처리 → 추론 → 바닥 영역 필터. 조각 단위 저장/이어 돌리기 |
| `scripts/smoke_w022.sh` | 환경 검증 |
| `configs/splits.yaml` | 분할안 B |

## 원본 설정과 다른 점

| 원본 (GaugeAlign) | 여기 | 이유 |
|---|---|---|
| conda 환경 2개, torch 2.0.1 / CUDA 11.8 | Colab의 torch와 CUDA 그대로 | Colab에 conda가 없고, 최신 파이썬용 torch 2.0.1이 없음 |
| RTX 3090 2장 | GPU 1장, 순차 실행 | Colab 제약 |
| test 5개 장면 고정 | train/val/test 아무 장면 | 우리 분할안 |
| 장면 통째로 실행 | 1,800프레임(1분) 조각 | 세션 끊김 대비 |
| — | `fvcore`, `pyquaternion`, `pytorch_lightning`, `shapely` 추가 | 실행에 필요한데 원본 요구사항 파일에 없음 |

**조각 실행의 영향:** 조각이 바뀔 때 추적기의 기억이 초기화되어 1분 경계에서 객체 ID가 끊깁니다.
추적 지표(AssA/HOTA)나 경보 결과를 논문 방식과 똑같이 내야 하면 `CHUNK=0`으로 돌리세요.

## 주의

- 토큰, 키, 데이터, 가중치를 커밋하지 마세요. 노트북은 **출력을 지운 상태로** 커밋합니다
  (Colab: 수정 → 모든 출력 지우기).
- `00`/`01`의 GPU 구간은 Colab에서 확인해야 합니다. 로컬에서는 데이터 다운로드, 전처리, 채점기,
  조각 실행 로직(추론은 대체 스크립트)만 검증했습니다.

## 로컬 테스트

```bash
python -m unittest discover -s tests -v
```

## 출처와 라이선스

- GaugeAlign: MIT — 실행 시 내려받으며 여기에 복사하지 않습니다.
- NVIDIA TAO PyTorch backend: Apache-2.0 / Sparse4D 가중치: NVIDIA Open Model License
- 데이터셋 `nvidia/PhysicalAI-SmartSpaces`: CC-BY-4.0
- TrackEval fork: [ZIOVISION/AIC2025_Track1_ZV](https://github.com/ZIOVISION/AIC2025_Track1_ZV)
