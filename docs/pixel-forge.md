# PixelForge — 게임용 픽셀아트 애니메이션 최적화

> Owns: `pixel-forge` CLI and the `pixel_forge/` package — native pixel grid analysis, swappable palettes with important-colour protection, trimming / de-duplication / packing, index · sparse · ASTC textures, GPU memory, quality and regression checks, the comparison page and engine export · Index: [docs/README.md](README.md)

AI로 생성한 캐릭터 이미지를 **실제 모바일 게임에 넣을 수 있는, 메모리 목표에 맞춘 픽셀아트 애니메이션**으로
바꾸는 도구입니다. 생성·배경 제거·Backbone Lattice 픽셀 복원·큐레이션은 기존 `sprite_gen` 이 맡고,
PixelForge 는 그 결과물(또는 다른 도구에서 온 프레임)을 받아 게임 리소스 쪽을 맡습니다.

`sprite_gen/` 코드는 고치지 않습니다. `pixel_forge/` 는 `sprite_gen` 의 측정된 부품
(`detect_pixel_grid`, `grid_snap_downscale`, `palette.lock.json` 형식)만 가져다 쓰므로, 원본 sprite-gen
업데이트를 그대로 병합할 수 있습니다.

## 1. 빠른 시작

```bash
pip install -e ".[yaml]"                 # pixel-forge 콘솔 스크립트 (YAML 설정은 선택)
pixel-forge demo ./swordsman             # 실험용 합성 검객 (idle 4 · run 6 · attack 5 프레임)
pixel-forge analyze ./swordsman          # 현재 비용, 실제 픽셀 해상도, 낭비 요소
pixel-forge optimize ./swordsman --config examples/optimization.yaml --out ./pf --export
open ./pf/compare.html                   # 애니메이션 비교 화면
pixel-forge export ./swordsman --candidate native-p32-sparse_indexed --out ./pf/export
pixel-forge palette-lock ./swordsman --size 64 --out palette.lock.json
pixel-forge verify approved/report.json ./pf/report.json   # 화질 회귀 검증 (CI 용, 실패 시 exit 1)
```

입력은 애니메이션별 폴더입니다. 모든 프레임은 같은 캔버스 크기를 공유합니다.

```
chr.player.sword/
  pixelforge.json      선택: {"name", "pivot": [x, y], "animations": {"idle": {"fps": 8, "loop": true}}}
  idle/000.png 001.png ...
  run/...
```

PNG 만 바로 들어 있는 폴더는 애니메이션 하나로 읽습니다. 피벗을 주지 않으면 sprite-gen 의 foot-centroid
규칙(실루엣 하단 20% 의 무게중심, 바닥선)으로 정합니다.

## 2. 무엇이 구현되어 있나

| 기능 | 상태 | 위치 |
|---|---|---|
| 실제 픽셀 해상도 분석 | ✅ 정확 격자(GCD, 무손실) → 잡음 허용 정수 격자 → sprite-gen Backbone Lattice 측정 순 | `analysis/grid.py` |
| 공유 팔레트 / 알고리즘 교체 | ✅ `median-cut` · `kmeans`, 거리 `oklab` · `weighted`(redmean) · `rgb` | `palette/quantize.py`, `palette/colorspace.py` |
| 중요 색상 보호 | ✅ 지정 색 + 팔레트가 잃을 색 자동 탐지(가장 '튀는' 색부터, 슬롯의 1/8 까지) | `palette/quantize.py` |
| 팔레트 영구 고정 | ✅ sprite-gen `palette.lock.json` 형식 그대로 읽고 씀 | `palette/lock.py` |
| 알파 이진화 | ✅ 팔레트·논리 해상도 후보 (α ≥ 128) | `palette/quantize.py` |
| 프레임별 트리밍 · 피벗 보정 | ✅ 오프셋 보존, 프레임별 로컬 피벗 출력 | `optimization/frames.py` |
| 프레임 중복 제거 | ✅ 정확 일치 기본, 근사 병합은 `dedupe.tolerance` 로 옵트인 | `optimization/frames.py` |
| 텍스처 아틀라스 패킹 | ✅ MaxRects BSSF, 패딩, POT 옵션 | `optimization/pack.py` |
| GPU 메모리 계산 | ✅ rgba8 · rgba4444 · indexed · sparse_indexed · ASTC 4×4~12×12 · ETC2, 밉맵 옵션 | `compression/formats.py` |
| 투명 타일 제거 | ✅ 빈 타일 제거 + 동일 타일 1회 저장 + 16bit 타일맵 | `compression/tiles.py` |
| 팔레트 인덱스 텍스처 출력 | ✅ `index.png`(R8, 0=투명) + `palette.png`(256×1 LUT) + 참조 셰이더 | `exporters/` |
| ASTC 압축 비교 | ✅ 메모리는 항상 정확, 화질은 `astcenc` 가 있을 때 실제 왕복으로 측정 | `compression/astc.py` |
| 색상 수별 화질 자동 비교 · 메모리 목표 추천 | ✅ 후보 전체 측정 → 판정 → 추천 / 최고 화질 / 최소 메모리 | `optimization/optimizer.py` |
| 원본 화질 손실 분석 | ✅ OKLab ΔE, 실루엣 IoU, PSNR, 깜빡임, 중요 색 손실, 피벗 이동 | `quality/metrics.py` |
| 애니메이션 화질 회귀 검증 | ✅ `pixel-forge verify` | `quality/regression.py` |
| 애니메이션 비교 화면 | ✅ 단독 HTML (서버 불필요) | `viewer/` |
| 게임 엔진별 내보내기 | ✅ Godot SpriteFrames · Bevy 아틀라스 JSON · Unity(TexturePacker JSON-Hash) · 범용 `sprite.json` | `exporters/export.py` |

아직 하지 않은 것은 [8. 다음 단계](#8-다음-단계)에 있습니다.

## 3. 최적화 요청

JSON 은 항상, YAML 은 PyYAML 이 있을 때 읽습니다. 모든 키는 생략 가능하며 기본값은
[`examples/optimization.yaml`](../examples/optimization.yaml) 과 같습니다.

```yaml
optimization:
  target_memory_reduction: 90       # %, 기준 = 소스 프레임마다 RGBA8 텍스처 1장
  preserve: {silhouette: true, pivot: true, animation_timing: true}
  palette:
    candidates: [16, 32, 48, 64, 128, 256]
    algorithm: median-cut           # median-cut | kmeans
    distance: oklab                 # oklab | weighted | rgb
    protect: ["#FF2030"]            # 항상 슬롯을 갖는 색
    auto_protect: true
    lock: null                      # palette.lock.json 을 그대로 쓰는 후보 추가
  resolution: {detect_native_pixel_grid: true, allow_measured_grid: true}
  compression:
    candidates: [rgba8, indexed, sparse_indexed, astc_4x4]
    tile: 8
  packing: {padding: 1, max_size: 4096, power_of_two: false, mipmaps: false}
  dedupe: {tolerance: 0}
  quality: {}                       # quality.metrics.Thresholds 덮어쓰기
```

- 8bit 인덱스 텍스처는 0 을 투명으로 쓰므로 불투명 색은 최대 **255** 색입니다. `256` 후보는 255 로 잘립니다.
- 팔레트 크기가 세트의 고유 색 수 이상이면 그 후보는 무손실이고, 그보다 큰 후보는 만들지 않습니다.
- 팔레트 후보는 인덱스 형식(`indexed`, `sparse_indexed`)으로만, 트루컬러 형식(`rgba8`, `astc_*` …)은 팔레트 없는 후보로만 만듭니다.
- `animation_timing` 은 항상 지켜집니다: 중복 제거는 저장만 합치고 재생 단계를 지우지 않습니다.
  `preserve.silhouette: false` / `pivot: false` 는 해당 검사를 판정에서 뺍니다.

## 4. 후보와 판정

후보 = 해상도(`source` / `native`) × 팔레트(없음 / N색 / 고정) × 형식. 후보마다 다음을 합니다.

1. 논리 해상도 복원(선택) → 공유 팔레트 양자화(선택) → 알파 이진화 → 프레임별 트리밍 → 중복 제거 → 아틀라스 패킹
2. **메모리** = 그 형식으로 GPU 에 올라가는 크기 (`compression/formats.py`)
3. **화질** = 모든 애니메이션의 모든 단계를 아틀라스에서 다시 그려 원본 캔버스 크기로 펼친 뒤 원본과 비교

| 판정 | 의미 |
|---|---|
| 원본 (`source`) | 기준선: 소스 프레임마다 RGBA8 텍스처 1장 |
| 추천 후보 (`recommended`) | 목표 달성 + 화질 양호 이상 중, 등급이 가장 높고 그 안에서 가장 작은 것 |
| 후보 (`candidate`) | 목표 달성 + 화질 양호 이상 |
| 검수 필요 (`review`) | 목표 달성, 그러나 화질 검사(중요 색 손실, 외곽선, 깜빡임, 피벗, ΔE) 중 하나 이상 실패 |
| 목표 미달 (`below_target`) | 메모리 절감이 목표에 못 미침 |
| 품질 미측정 (`unmeasured`) | 목표 달성, 화질을 이 환경에서 잴 수 없음 (`astcenc` 없음) — 숫자를 지어내지 않습니다 |

목표를 만족하는 후보가 없어도 결과에는 **최고 화질** 후보와 **최소 메모리** 후보가 함께 나옵니다.

### 화질 지표 (`quality/metrics.py`)

| 지표 | 정의 | 기본 기준 (우수 / 양호) |
|---|---|---|
| ΔE 평균 · p99 | 둘 다 불투명한 픽셀의 OKLab 거리 (0.02 ≈ 겨우 보이는 차이) | 0.012 · 0.06 / 0.03 · 0.12 |
| 실루엣 IoU | α ≥ 128 마스크의 IoU | 0.995 / 0.98 |
| 깜빡임 | 원본에서 연속 두 프레임 사이 그대로인 픽셀 중 후보에서 바뀐 비율 | 0.5% / 2% |
| 중요 색 손실 | 보호 색 픽셀 중 ΔE 0.05 넘게 변하거나 사라진 비율 | 10% 넘으면 검수 필요 |
| 피벗 이동 | foot 피벗의 이동 거리 | 0.5px 넘으면 검수 필요 |
| PSNR | 알파 곱 RGB 기준 (JSON 의 `null` = 완전히 같음) | 참고용 |

기준값은 출발점입니다. 프로젝트마다 `quality:` 로 조정합니다.

## 5. 측정 결과 (합성 검객)

`.venv/bin/python benchmarks/synthetic_swordsman.py` 의 실제 출력입니다 (40×48 논리 해상도를 4배 확대한
160×192 캔버스, 15 프레임). 합성 데이터의 수치이므로 실제 캐릭터에서는 직접 측정해야 합니다.

| 입력 | 추천 후보 | 화질 | 메모리 | 절감 |
|---|---|---|---|---|
| 원본 | — | — | 1800.0 KiB | 0% |
| 잡음 없음 | 논리 해상도 복원(40×48) + 25색(무손실) + 인덱스 + 투명 타일 제거 | 무손실 | 8.3 KiB | 99.5% |
| 색 잡음 ±6 | 254색 + 인덱스 + 투명 타일 제거 | 우수 (ΔE 0.0043) | 126.0 KiB | 93.0% |

잡음 ±6 입력에서 최소 메모리 후보는 논리 해상도 복원 + 16색 + 투명 타일 제거(11.3 KiB, 99.4%, 양호)였습니다.
`astcenc` 5.3.0 으로 측정했을 때, 잡음 없는 입력에서 ASTC 4×4 는 원본 해상도(4배 확대)에서 무손실이었고
논리 해상도 텍스처에서는 **깜빡임 3.4%** 로 검수 필요 판정이 나왔습니다 (잡음 ±6 입력에서는 원본 해상도 ASTC 가
깜빡임 1.3% 로 양호, 논리 해상도 ASTC 가 5.2% 로 검수 필요). 정지 이미지 비교로는 보이지 않는 종류의 손실입니다.

## 6. 비교 화면 (`compare.html`)

`pixel-forge optimize --out DIR` 가 만드는 단독 HTML 입니다 (네트워크·서버 없음). 원본과 추천 / 최고 화질 /
최소 메모리 후보가 나란히 재생되고, 표의 행을 클릭해 다른 후보를 열 수 있습니다.

- 재생 / 일시정지 / 한 프레임씩, 애니메이션 전환, ×1 ×2 ×4 확대
- 오차 강조 · 외곽선 비교(원본 실루엣) · 픽셀 격자 표시(검출된 논리 격자) · 피벗 표시 ·
  색상 변화 추적(원본은 그대로인데 후보만 바뀐 픽셀 = 깜빡임) · 게임 배경 합성
- 선택한 후보의 `pixel-forge export` 명령을 복사

`--embed shown` 은 처음 보이는 열의 프레임만 넣어 파일을 줄입니다.

기존 sprite-gen 큐레이터(`sprite_gen/serve/curator`)에 이 화면을 탭으로 합치는 일은 다음 단계입니다.
큐레이터 코드를 고치지 않고 먼저 단독 페이지로 검증했습니다.

## 7. 내보내기 (`pixel-forge export`)

| 파일 | 내용 |
|---|---|
| `sprite.json` | 프레임(아틀라스 rect, 트림 오프셋, 프레임 로컬 피벗), 애니메이션(고유 프레임 순서, fps, loop), 논리 캔버스, `draw_scale`, 메모리, 화질 |
| `atlas.png` | RGBA 아틀라스 (팔레트 후보는 팔레트 색으로 — 대체·미리보기용) |
| `index.png` · `palette.png` | R8 인덱스 아틀라스(0 = 투명) · 256×1 RGBA LUT. `lut[index] == atlas` 가 테스트로 보장됩니다 |
| `palette.lock.json` | 다음 실행에서 고정할 수 있는 팔레트 |
| `tiles.png` · `tilemap.bin` | `sparse_indexed`: 고유 타일 R8 아틀라스 · uint16 LE 타일맵 (0 = 빈 타일, n = 타일 n−1) |
| `atlas.astc` | ASTC 후보 + `astcenc` 있을 때 |
| `shaders/` | 팔레트 조회 참조 셰이더: `palette_lookup.wgsl` (Bevy), `palette_lookup.gdshader` (Godot 4). 엔진 안에서 컴파일 검증은 아직 하지 않았습니다 |
| `godot/*.tres` | `SpriteFrames` (AtlasTexture + margin 으로 트림 복원) |
| `bevy/*.atlas.json` | `TextureAtlasLayout` rect (min/max), 오프셋, 앵커, 애니메이션 인덱스 |
| `unity/*.json` | TexturePacker JSON-Hash (trimmed, spriteSourceSize, pivot 은 좌상단 기준 정규화) |

테스트는 `sprite.json` 만으로 모든 애니메이션 단계를 다시 그려 측정한 프레임과 바이트 단위로 같은지 확인합니다
(`tests/pixel_forge/test_export_cli.py`).

## 8. 다음 단계

- sprite-gen 런 폴더(`frames-manifest`, 큐레이션 결과)를 입력으로 직접 받기
- 비교 화면을 sprite-gen 큐레이터의 탭으로 통합
- 무림 PR 85 의 리소스별 압축 정책을 설정 프리셋으로 이식 (이 저장소에서는 PR 85 코드에 접근하지 않았고,
  같은 기능을 범용으로 새로 구현했습니다)
- 참조 셰이더를 Bevy / Godot 프로젝트 안에서 컴파일·렌더 검증
- 실기기 메모리 계측값을 받아 예측치와 비교하는 피드백 경로 (무림 → PixelForge)
- 실제 AI 생성 캐릭터로 기본 화질 기준값 보정

## 9. 무림과의 관계

| PixelForge | Murim |
|---|---|
| 캐릭터 이미지 제작 | 게임 내 캐릭터 동작 |
| 픽셀 복원 | Bevy 렌더링 |
| 색상 및 팔레트 최적화 | 팔레트 복원 셰이더 |
| 범용 트리밍과 패킹 | 게임 고유 리소스 규격 |
| 텍스처 압축 | 기기별 텍스처 로딩 |
| GPU 메모리 예상치 | 실제 전투 메모리 계측 |
| 범용 애니메이션 검수 | 전투 효과 및 잔상 검증 |

```mermaid
flowchart LR
    A[PixelForge] --> B[최적화된 에셋]
    B --> C[Murim Asset Pipeline]
    C --> D[Bevy 게임 실행]
    D --> E[실기기 성능 측정]
    E --> F[최적화 결과 피드백]
    F --> A
```

무림의 게임 로직과 비공개 캐릭터 원본은 이 저장소에 넣지 않습니다. 테스트와 벤치마크는 코드로 그리는
합성 캐릭터(`pixel_forge/synthetic.py`)만 씁니다.

## 10. 코드 구조

```
pixel_forge/
├── core.py          SpriteSet / Animation, 폴더 입출력
├── config.py        최적화 요청 (JSON / YAML)
├── analysis/        grid.py (실제 픽셀 해상도), report.py (analyze)
├── palette/         colorspace.py, quantize.py (선택·매핑·보호), lock.py
├── optimization/    frames.py (트림·중복·피벗), pack.py (MaxRects), optimizer.py (후보·판정)
├── compression/     formats.py (GPU 메모리), tiles.py (투명 타일), astc.py (astcenc)
├── quality/         metrics.py (화질), regression.py (회귀 검증)
├── exporters/       export.py (+ shaders/)
├── viewer/          compare.html, html.py
├── synthetic.py     테스트·데모용 합성 검객
└── cli.py           pixel-forge
```
