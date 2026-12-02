# VisionAce Improved

**원본 이미지 라벨링과 자동 라벨링을 개선한 별도 Windows 배포판**입니다. 기준은 [VisionAce v1.8.1](https://github.com/NS-DDC/claude_code/releases/tag/v1.8.1)이며, 이 저장소의 `improvements/visionace-v1.9` 브랜치와 `v1.9.0-improved.6` 릴리스로 구분합니다. [원본 출처](docs/UPSTREAM.md) · [변경 이력](CHANGELOG.md)

## Windows에서 바로 실행

1. [개선판 릴리스](https://github.com/NS-DDC/DL-bbox-mask-TrainTool/releases/tag/v1.9.0-improved.6)에서 `VisionAce-Improved-v1.9.0-improved.6-Windows-x64-CPU.zip`을 받습니다.
2. ZIP **전체를 압축 해제**하고 `VisionAce-Improved.exe`를 실행합니다.
3. `_internal` 폴더는 exe 옆에 그대로 둡니다. Python 설치는 필요 없습니다.

Windows 10/11 64비트, CPU용입니다. 추론 라이브러리를 포함하므로 exe 하나만 따로 복사하면 실행되지 않습니다. 모델 가중치는 별도로 준비합니다. 설정과 로그는 `%USERPROFILE%\.visionace-improved\`에 저장됩니다.

## 원본 이미지로 라벨링

`Ctrl+O`로 이미지 폴더를 열고 클래스를 추가한 뒤 `W`로 박스, `E`로 마스크를 그립니다. 화면 배율과 상관없이 좌표는 **저장된 원본 이미지 크기**를 기준으로 합니다.

- `Ctrl+1`: 원본 픽셀 배율. `Ctrl+0`: 화면에 맞춤. 휠: 확대·축소. 선택 모드(`Q`)에서는 **우클릭 드래그**로 이동하며, 모든 모드에서 **`Space+좌클릭 드래그`** 또는 휠 클릭 드래그를 사용할 수 있습니다. 분할 모드에서는 휠로 브러시 크기, `Ctrl+휠`로 배율을 조절합니다.
- `Ctrl+S`: 실제로 편집한 이미지들의 라벨만 저장. 목록에서 이미지를 클릭해 보기만 한 경우 라벨 파일을 만들거나 다시 쓰지 않습니다. `S`: 현재 편집을 저장 후 다음으로.
- `A`, `D`, `X`: 현재 편집을 유지하고 이전/다음 이미지로 이동. 자동 저장을 켜면 변경된 라벨만 저장하며, 꺼져 있어도 메모리의 작업은 유지합니다.
- `Ctrl+Z`, `Ctrl+Y`: 현재 이미지의 실행 취소·다시 실행. 다른 이미지의 자동 라벨 결과에는 영향을 주지 않습니다.
- `F`: 확인 후 **실제 원본 이미지·현재 라벨·GT·동일한 images/ 복사본을 함께 삭제**합니다. 편집 메뉴의 **최근 이미지 삭제 복구**로 복원할 수 있습니다. 복구 파일은 원본 폴더의 `.visionace-trash/` 안에 이미지 검색에서 제외되는 `.bin`으로 보관합니다. 영구 삭제는 아닙니다.

기본 저장은 **라벨만 저장**하며 원본을 덮어쓰거나 다시 인코딩하지 않습니다. `설정 → 저장할 때 원본을 images/에 그대로 복사`를 켜면 원본 바이트를 그대로 복사합니다. 다른 파일이 이미 있으면 덮어쓰지 않고 오류를 표시합니다.

JPEG/PNG/BMP/TIF/TIFF와 한글 경로를 지원합니다. EXIF 방향을 자동 회전하지 않아 화면과 추론이 같은 원본 픽셀 축을 사용합니다. 16비트 TIFF 파일은 원본을 그대로 보존하지만 화면과 모델 입력은 8비트 BGR 버퍼입니다. 다중 페이지 TIFF 전체 페이지 편집이나 타일 기반 초대형 이미지 처리는 포함하지 않습니다.

```text
원본폴더/
├── wafer.tif                       # 수정하지 않는 원본
├── labels/
│   ├── wafer.txt                   # YOLO 원본 크기 기준 정규화 좌표
│   └── .visionace-project.json     # 클래스 번호·이름·색상
├── gt_image/클래스명/wafer.png       # 원본 WxH 픽셀 마스크
└── images/wafer.tif                # 원본 복사를 켰을 때만 생성
```

클래스 번호가 바뀌지 않도록 프로젝트별 목록을 저장합니다. `classes.txt`가 있으면 줄 순서를 클래스 ID로 가져옵니다. 이름이 같은 `wafer.jpg`와 `wafer.png`는 하나의 YOLO 파일을 공유하게 되므로 함께 열지 못하게 검사합니다. 클래스 삭제는 번호 변경을 방지하기 위해 라벨이 없는 프로젝트의 마지막 클래스만 허용합니다.

클래스 목록의 `[번호]`와 **저장 클래스 ID** 입력칸은 TXT 첫 열에 저장되는 실제 번호입니다. YOLO ID는 `0`부터 시작합니다. 기존 숫자 단축키 `1~9, 0`은 각각 ID `0~9`를 선택하므로, 원하는 번호를 직접 지정하려면 저장 클래스 ID 입력칸을 사용하세요. 다시 열 때 다른 클래스의 마스크가 있더라도 현재 그리기 클래스는 자동으로 바뀌지 않습니다. 기존에 잘못 저장된 라벨 번호를 임의로 재분류하지는 않습니다.

## 자동 라벨링

1. `파일 → 모델 불러오기`에서 **로컬 모델 파일**을 선택합니다.
2. `AUTO`를 선택하거나 `YOLO`/`RT-DETR`를 직접 지정합니다. `best.pt`처럼 파일명에 모델 종류가 없어도 구조로 판별합니다.
3. `도구 → 자동 라벨링`에서 신뢰도, 모델 입력 크기, 장치, 라벨 종류와 범위를 선택합니다.
4. 기본값은 기존 라벨이 있는 이미지 건너뛰기입니다. 필요하면 추가 또는 교체를 고릅니다.
5. 결과를 검토하고 `Ctrl+S`로 저장합니다. 오류는 대화상자의 상세 목록과 로그에서 확인합니다.

자동 저장이 켜져 있으면 결과를 이미지마다 바로 저장합니다. 꺼져 있어도 `A/D/X`로 이동할 때 결과를 버리지 않으며, 종료 시 미저장 작업을 확인합니다. 교체 모드에서도 검출 결과가 0개면 기존 라벨을 기본적으로 유지합니다. 기존 라벨을 빈 결과로 지우려면 대화상자의 별도 옵션을 선택해야 합니다.

실행 전 **모델 클래스 → 프로젝트 저장 ID** 대응표를 확인할 수 있습니다. 빈 프로젝트는 검출 순서와 관계없이 모델의 원래 ID를 유지합니다. 기존 프로젝트는 같은 이름의 기존 ID를 유지하고 새로운 클래스를 뒤에 추가합니다.

추론 크기는 모델 입력 크기입니다. 화면 해상도나 원본 파일을 바꾸지 않습니다. 아주 작은 객체는 모델 입력에서 작아지므로 크기를 늘릴 수 있지만 메모리 사용도 증가합니다. 정사각형 마스크 패딩을 제거하고 원본 좌표로 복원합니다. 분할 모델은 폴리곤 또는 픽셀 마스크로 결과를 받으며, 내부 구멍을 유지하려면 픽셀 마스크를 선택하세요.

| 모델 | 이 배포판의 지원 범위 |
|---|---|
| 학습된 Ultralytics YOLO `.pt` | 탐지·인스턴스 분할 |
| 학습된 Ultralytics RT-DETR `.pt` | 탐지, 사용자 파일명 지원 |
| Keras `.h5`/`.keras` | 별도 소스 환경에서 NHWC 분할 확률 모델만 지원; exe에는 TensorFlow 미포함 |
| DINOv3 `.pth` 백본 | 직접 추론 미지원. 별도 탐지/분할 헤드·설정·어댑터 필요 |
| Grounding DINO / Paddle / Hugging Face RT-DETR / ONNX / 임의 state_dict | 해당 형식의 어댑터 미포함 |

DINOv3와 Grounding DINO는 서로 다른 모델입니다. [DINOv3 공식 detector 구현](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/detectors.py)은 백본과 검출 헤드를 따로 구성합니다. 백본 파일을 YOLO처럼 불러오는 경로는 성공으로 표시하지 않습니다.

exe의 `auto` 장치는 CPU입니다. 소스 환경에 CUDA PyTorch를 설치한 경우 `auto`는 사용 가능한 CUDA를 선택하고, `0` 또는 `cuda:0`으로 직접 지정할 수 있습니다. 사용 불가능한 GPU를 선택하면 오류를 보여 줍니다. 모델 로드 실패 시 이전 모델은 유지되며, 추론 실패로 기존 라벨을 지우지 않습니다.

## 다른 프로그램의 라벨 가져오기

`파일 → 외부 라벨/GT 가져오기`에서 폴더 또는 파일을 선택하고 **변환 미리보기**를 누릅니다. 연결되는 이미지 수·누락된 파일명·외부 클래스와 저장 ID의 대응표를 확인한 뒤 적용합니다. 원본 이미지는 현재 프로젝트에서만 찾아 사용하며 외부 라벨의 이미지 경로나 내장 이미지 데이터는 따라가지 않습니다.

| 형식 | 지원 범위 |
|---|---|
| YOLO TXT | 정규화 박스·폴리곤. 직접 선택한 폴더/파일 및 labels/train 구조. classes.txt, data.yaml/dataset.yaml의 names, obj.names, VisionAce 메타데이터 지원 |
| LabelMe JSON | rectangle·polygon. 다른 shape_type은 오류로 표시 |
| Pascal VOC XML | 1부터 시작하는 inclusive xmin/ymin/xmax/ymax 박스. 내부 원본 픽셀 좌표로 변환 |
| COCO JSON | bbox의 x/y/width/height 및 폴리곤 segmentation. 비연속 category_id는 클래스 이름으로 매핑. RLE 마스크는 미지원으로 표시하며 임의의 박스로 대체하지 않음 |
| gt_image/클래스명/이미지명 | 원본과 같은 크기의 단일 클래스 마스크. 색상별 클래스 팔레트가 필요한 마스크는 가져오지 않음 |

기존 클래스 이름이 같으면 기존 프로젝트 번호를 유지합니다. 이름이 없고 번호만 있는 YOLO는 `classes.txt` 등을 함께 제공하세요. 번호 의미가 동일한 데이터셋이라면 **현재 프로젝트 ID 사용**을 명시적으로 선택할 수 있습니다. 이미지 크기가 다르면 자동 확대·축소하지 않고 오류를 표시합니다.

기본 정책은 **기존 라벨 건너뛰기**입니다. **추가**는 기존 라벨을 유지하며 동일한 라벨의 중복 추가를 방지하고, **교체**는 확인한 이미지의 라벨을 바꿉니다. 기존 파일은 라벨 폴더의 `.visionace-import-backups/`에 먼저 보관하며, 적용 중 I/O 실패 시 이미 바꾼 파일을 되돌립니다. 비정상 종료·디스크 자체 장애까지 여러 파일 전체의 원자성을 보장하는 방식은 아닙니다.

형식 기준: [Ultralytics YOLO](https://docs.ultralytics.com/datasets/detect/), [LabelMe 예시](https://github.com/wkentaro/labelme/blob/main/examples/bbox_detection/data_annotated/2011_000003.json), [COCO 공식 API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py).

## 소스 실행과 빌드

이 작업에서는 사용자 PC에서 아래 명령을 실행하지 않았습니다. 필요할 때 별도의 개발/검증 PC에서 사용하세요.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
python -m pip install -r requirements.txt
python main.py
```

선택적인 Keras 분할 지원은 해당 소스 가상환경에 TensorFlow/Keras를 별도로 설치해야 합니다. 입력은 NHWC, RGB 또는 grayscale, float32/255이며 출력은 픽셀별 확률입니다. 임의의 분류 모델이나 다른 전처리의 체크포인트를 자동 변환하지 않습니다.

Windows exe 빌드는 GitHub Actions의 `Windows portable CPU release`에서 수행합니다. `improvements/**` 브랜치는 회귀 검사, `v1.9.0*` 태그는 검사 후 exe 빌드·릴리스 업로드를 수행합니다. 수동 `workflow_dispatch`는 릴리스용 ZIP을 Actions artifact로 만듭니다. 자세한 파일은 [workflow](.github/workflows/windows-release.yml), [spec](visionace.spec), [requirements](requirements.txt)를 참고하세요.

## 검증 경계

사용자의 PC에서는 테스트·앱 실행·모델 추론·패키지 설치·exe 빌드를 하지 않았습니다. 배포는 GitHub Windows 러너의 회귀 검사와 exe 기동·Qt 화면 렌더링·네이티브 라이브러리 검사가 성공한 경우에만 진행됩니다. 결과는 ZIP의 `verification/`, 빌드 출처는 `build-provenance.json`, 정확한 패키지 버전은 `requirements-resolved.txt`에서 확인하세요.

사용자의 실제 학습 모델과 실제 이미지에 대한 정확도, GPU 동작, 장시간 대용량 작업은 검증하지 않았습니다. 저장은 파일별 원자적 교체이며 여러 파일 전체를 하나로 되돌리는 트랜잭션은 아닙니다. 문제가 있으면 로그와 모델 형식, 이미지 크기, 재현 순서를 남겨 주세요.

의존성 고지는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다. 원본 README의 MIT 표시는 유지하되, 번들에 포함한 각 라이브러리의 라이선스는 별도로 적용됩니다.
