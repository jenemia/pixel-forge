<h1 align="center">pixel-forge</h1>

<p align="center"><b>AI로 만든 픽셀아트 애니메이션을 모바일 게임의 메모리 목표에 맞추는 도구</b></p>

<p align="center">

[English](README.md) · **한국어**

</p>

이 저장소는 [aldegad/sprite-gen](https://github.com/aldegad/sprite-gen)의 포크입니다.
sprite-gen 자체의 설명, 설치, 사용법은 **원본 저장소의 README**를 보세요. 이 README는 이 포크에서 바꾼 것만 다룹니다.

---

## 왜 수정했나

sprite-gen은 이미지 한 장에서 투명 배경의 스프라이트 애니메이션을 만들어 줍니다. 그런데 그 결과를 그대로 게임에 넣으면 문제가 세 가지 남습니다.

1. **메모리가 너무 큽니다.** 프레임마다 RGBA8 텍스처를 한 장씩 올리면, 41프레임짜리 공격 동작 하나가 GPU에서 약 12.5 MB를 차지합니다. 캐릭터와 동작이 늘어나는 모바일 게임에서는 감당하기 어렵습니다.
2. **대부분이 빈 공간입니다.** 캐릭터 주변의 투명 픽셀, 프레임 사이에 그대로인 부분, 실제 픽셀 해상도보다 크게 확대된 캔버스가 모두 메모리를 씁니다.
3. **줄였을 때 무엇이 망가졌는지 알 수 없습니다.** 색을 줄이거나 압축하면 색, 외곽선, 피벗, 프레임 간 깜빡임이 바뀔 수 있는데, 정지 이미지를 눈으로 비교해서는 잘 보이지 않습니다.

그래서 sprite-gen이 만든 결과물(또는 다른 도구에서 온 프레임)을 받아 **게임 리소스 쪽을 맡는 별도 패키지 `pixel_forge`** 를 더했습니다. 줄이는 방법마다 메모리를 계산하고, 원본과 비교해 몇 픽셀이 어떻게 바뀌었는지 숫자로 남긴 뒤, 목표를 만족하는 후보를 추천합니다.

`sprite_gen/` 코드는 고치지 않았습니다. `pixel_forge`는 sprite-gen의 측정된 부품(픽셀 격자 검출, 격자 축소, `palette.lock.json` 형식)만 가져다 쓰므로, 원본 sprite-gen의 업데이트를 계속 병합할 수 있습니다.

## 무엇을 바꿨나

| 바뀐 곳 | 내용 |
|---|---|
| `pixel_forge/` (새 패키지) | 실제 픽셀 해상도 분석, 공유 팔레트(median-cut · k-means, OKLab · PerfectPixel 가중 거리 2ΔR²+4ΔG²+3ΔB² 등)와 중요 색 보호, 프레임 트리밍 · 중복 제거 · 아틀라스 패킹, 인덱스 · 투명 타일 제거 · ASTC 텍스처, 8×8 보이는 픽셀 타일 형식의 인코더와 참조 디코더, GPU 메모리 계산, 화질 지표와 회귀 검증, 비교 화면, Godot · Bevy · Unity 내보내기 |
| `pixel-forge` 명령 | `demo`, `analyze`, `optimize`, `export`, `palette-lock`, `verify`, `figure` |
| `tests/pixel_forge/` | 새 테스트 78개 (타일 형식의 바이트 규격, 손상 데이터 거부, 왕복 일치 등) |
| `pyproject.toml` | `pixel-forge` 콘솔 스크립트, `pixel_forge` 패키지와 데이터, 선택 의존성 `yaml` |
| `docs/pixel-forge.md` | 기능, 설정, 판정 기준, 타일 규격, 내보내기 형식 전체 설명 |
| `docs/assets/pixel-forge/` | 아래 전후 비교 그림과 수치 CSV |

## 효과

원본 저장소에 있는 팔라딘 공격 GIF(`docs/assets/attack-paladin.gif`, 41프레임, 318×240)로 잰 결과입니다. 각 행은 저장된 바이트를 참조 디코더로 다시 그린 것이고, 오른쪽 열은 원본과의 채널별 차이를 4배로 키운 것입니다.

<p align="center">
  <img src="docs/assets/pixel-forge/paladin-before-after.png" width="960" alt="팔라딘 0, 14, 28 프레임: 원본, RGB 타일, 16색 인덱스 타일, 255색 인덱스 타일, 4배 차이 열">
</p>
<p align="center">
  <img src="docs/assets/pixel-forge/paladin-bytes.png" width="720" alt="버전별 바이트: 원본 12,516,480, RGB 타일 2,864,568, 16색 타일 1,084,548, 255색 타일 1,088,372">
</p>

| 버전 | 바이트 | 절감 | RGB MAE | 바뀐 보이는 픽셀 | 화면상 동일 |
|---|---:|---:|---:|---:|:---:|
| 원본 (프레임마다 RGBA8 텍스처) | 12,516,480 | 0% | 0 | 0 | ✅ |
| 트리밍 + RGB 타일 (8×8, 보이는 픽셀만) | 2,864,568 | 77.11% | 0 | 0 | ✅ |
| 16색 팔레트 + 인덱스 타일 | 1,084,548 | 91.34% | 10.31 | 874,150 | — |
| 255색 팔레트 + 인덱스 타일 | 1,088,372 | 91.30% | 3.12 | 850,652 | — |

- **색을 하나도 바꾸지 않고 77% 줄었습니다.** RGB 타일은 보이는 픽셀의 색과 알파를 그대로 지킵니다(투명한 곳의 숨은 RGB만 저장하지 않습니다).
- **90% 넘게 줄이려면 색이 바뀝니다.** 이 GIF는 프레임 전체에 8,797색을 쓰고 있어서, 팔레트 후보는 91%까지 줄어드는 대신 색 변화가 생깁니다. 어느 쪽을 쓸지는 숫자와 그림을 보고 고를 수 있습니다.
- 합성 검객 벤치마크(`benchmarks/synthetic_swordsman.py`, 15프레임, 1800 KiB)에서는 실제 픽셀 해상도를 복원하면 색 변화 없이 99.6%(7.1 KiB), 색 잡음이 있는 입력에서는 화질 '우수' 판정으로 93.6%(114.7 KiB)까지 줄었습니다. 합성 데이터의 수치이므로 실제 캐릭터에서는 직접 재야 합니다.
- 바이트는 인코딩된 데이터로 CPU에서 계산한 값입니다. **실제 기기의 GPU 메모리는 아직 재지 않았습니다.**

모든 후보의 수치는 [paladin-results.csv](docs/assets/pixel-forge/paladin-results.csv)에 있습니다.

## 사용법

```bash
pip install -e ".[yaml]"
pixel-forge figure docs/assets/attack-paladin.gif --frames 0,14,28 \
  --out before-after.png --chart bytes.png --csv results.csv   # 위 그림과 표 다시 만들기
pixel-forge analyze ./my-character                              # 현재 비용과 낭비 요소
pixel-forge optimize ./my-character --out ./pf --export         # 후보 측정, 추천, compare.html
pixel-forge verify approved/report.json ./pf/report.json        # 화질 회귀 검사 (실패 시 exit 1)
```

입력 폴더 형식, 설정 키, 판정 기준, 타일 규격, 엔진별 내보내기 형식은 [docs/pixel-forge.md](docs/pixel-forge.md)에 있습니다.

## 검증

- `tests/pixel_forge`: 77개 통과, 1개 건너뜀(`astcenc`가 없는 환경)
- sprite-gen 기존 동작이 그대로인지: `tests/frames`, `tests/compose`, `tests/packaging` 740개 통과

## 라이선스와 출처

원본 sprite-gen(Copyright 2026 Alex Kim)은 Apache License 2.0이며, 이 포크도 같은 라이선스를 따릅니다. 원본의 [LICENSE](LICENSE)와 [NOTICE](NOTICE)를 그대로 둡니다. `sprite_gen/`, `SKILL.md`, PixelForge 외의 `docs/` 문서, `CHANGELOG.md`, 다른 언어 README는 원본 그대로입니다.
