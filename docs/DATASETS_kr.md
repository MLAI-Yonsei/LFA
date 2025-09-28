# 데이터셋 설치 방법

### 참고: 이 데이터셋 설치 문서는 [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md) 공식 레포지토리에서 직접 가져와 번역 및 수정되었습니다.

모든 데이터셋을 `$DATA`와 같은 하나의 폴더 아래에 두어 관리를 용이하게 하고, 소스 코드 수정을 피하기 위해 아래 지침에 따라 데이터셋을 구성하는 것을 권장합니다. 파일 구조는 다음과 같습니다.

```
$DATA/
|–– imagenet/
|–– caltech-101/
|–– oxford_pets/
|–– stanford_cars/
```

만약 일부 데이터셋이 이미 다른 곳에 설치되어 있다면, 중복 다운로드를 피하기 위해 `$DATA/dataset_name`에 원본 데이터를 가리키는 심볼릭 링크를 생성할 수 있습니다.

데이터셋 목록:
- [ImageNet](#imagenet)
- [Caltech101](#caltech101)
- [OxfordPets](#oxfordpets)
- [StanfordCars](#stanfordcars)
- [Flowers102](#flowers102)
- [Food101](#food101)
- [FGVCAircraft](#fgvcaircraft)
- [SUN397](#sun397)
- [DTD](#dtd)
- [EuroSAT](#eurosat)
- [UCF101](#ucf101)
- [ImageNetV2](#imagenetv2)
- [ImageNet-Sketch](#imagenet-sketch)
- [ImageNet-A](#imagenet-a)
- [ImageNet-R](#imagenet-r)

각 데이터셋을 준비하는 방법은 아래에 자세히 설명되어 있습니다. 향후 연구와의 재현성 및 공정한 비교를 보장하기 위해, 검증 세트가 테스트 세트로 사용되는 ImageNet을 제외한 모든 데이터셋에 대해 고정된 train/val/test 분할을 제공합니다. 고정된 분할은 원본 데이터셋에서 제공되거나(가능한 경우) 저희가 직접 생성했습니다.

### ImageNet
- `$DATA` 아래에 `imagenet/` 폴더를 생성합니다.
- `imagenet/` 아래에 `images/` 폴더를 생성합니다.
- [공식 웹사이트](https://image-net.org/index.php)에서 데이터셋을 다운로드하고, 학습 및 검증 세트를 `$DATA/imagenet/images`에 압축 해제합니다. 디렉토리 구조는 다음과 같아야 합니다.
```
imagenet/
|–– images/
|   |–– train/ # n01440764, n01443537 등 1,000개의 폴더 포함
|   |–– val/
```
- 이전에 ImageNet 데이터셋을 다운로드한 경우, 심볼릭 링크를 생성하여 학습 및 검증 세트를 `$DATA/imagenet/images`에 매핑할 수 있습니다.
- 이 [링크](https://drive.google.com/file/d/1-61f_ol79pViBFDG_IDlUQSwoLcn2XXF/view?usp=sharing)에서 `classnames.txt`를 `$DATA/imagenet/`에 다운로드합니다. 클래스 이름은 [CLIP](https://github.com/openai/CLIP/blob/main/notebooks/Prompt_Engineering_for_ImageNet.ipynb)에서 복사되었습니다.

### Caltech101
- `$DATA` 아래에 `caltech-101/` 폴더를 생성합니다.
- https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1 에서 `caltech-101.zip`을 다운로드하고 압축을 해제합니다. 압축 해제된 폴더 이름이 `caltech-101`일 수 있으며, 이 경우 폴더 이름을 `101_ObjectCategories`로 변경하고 `$DATA/caltech-101` 아래에 둡니다.
- 이 [링크](https://drive.google.com/file/d/1hyarUivQE36mY6jSomru6Fjd-JzwcCzN/view?usp=sharing)에서 `split_zhou_Caltech101.json`을 다운로드하여 `$DATA/caltech-101` 아래에 둡니다.

디렉토리 구조는 다음과 같아야 합니다.
```
caltech-101/
|–– 101_ObjectCategories/
|–– split_zhou_Caltech101.json
```

### OxfordPets
- `$DATA` 아래에 `oxford_pets/` 폴더를 생성합니다.
- https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz 에서 이미지를 다운로드합니다.
- https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz 에서 어노테이션을 다운로드합니다.
- 이 [링크](https://drive.google.com/file/d/1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs/view?usp=sharing)에서 `split_zhou_OxfordPets.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
oxford_pets/
|–– images/
|–– annotations/
|–– split_zhou_OxfordPets.json
```

### StanfordCars
- `$DATA` 아래에 `stanford_cars/` 폴더를 생성합니다.
- 이 [GitHub 이슈 코멘트](https://github.com/pytorch/vision/issues/7545#issuecomment-1631441616)에 제공된 링크를 사용하여 개별 데이터셋 파일(`cars_train.tgz`, `cars_test.tgz` 등)을 다운로드합니다.
- 이 [링크](https://drive.google.com/file/d/1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT/view?usp=sharing)에서 `split_zhou_StanfordCars.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
stanford_cars/
|–– cars_test\
|–– cars_test_annos_withlabels.mat
|–– cars_train\
|–– devkit\
|–– split_zhou_StanfordCars.json
```

### Flowers102
- `$DATA` 아래에 `oxford_flowers/` 폴더를 생성합니다.
- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz 와 https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat 에서 각각 이미지와 레이블을 다운로드합니다.
- [여기](https://drive.google.com/file/d/1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0/view?usp=sharing)에서 `cat_to_name.json`을 다운로드합니다.
- [여기](https://drive.google.com/file/d/1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT/view?usp=sharing)에서 `split_zhou_OxfordFlowers.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
oxford_flowers/
|–– cat_to_name.json
|–– imagelabels.mat
|–– jpg/
|–– split_zhou_OxfordFlowers.json
```

### Food101
- https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/ 에서 데이터셋을 다운로드하고 `food-101.tar.gz` 파일의 압축을 `$DATA` 아래에 해제하여 `$DATA/food-101/` 폴더를 생성합니다.
- [여기](https://drive.google.com/file/d/1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl/view?usp=sharing)에서 `split_zhou_Food101.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
food-101/
|–– images/
|–– license_agreement.txt
|–– meta/
|–– README.txt
|–– split_zhou_Food101.json
```

### FGVCAircraft
- https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz 에서 데이터를 다운로드합니다.
- `fgvc-aircraft-2013b.tar.gz`의 압축을 풀고 `data/` 디렉토리만 유지합니다.
- `data/`를 `$DATA`로 이동하고 폴더 이름을 `fgvc_aircraft/`로 변경합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
fgvc_aircraft/
|–– images/
|–– ... # 다수의 .txt 파일들
```

### SUN397
- `$DATA` 아래에 `sun397/` 폴더를 생성합니다.
- 이 [토렌트 링크](https://hyper.ai/en/datasets/5367)에서 데이터셋(`SUN397.tar.gz`)을 다운로드합니다. 또는 [PyTorch Vision 클래스 문서](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.SUN397.html)를 참고할 수 있습니다.
- `SUN397.tar.gz` 파일의 압축을 풀고 `SUN397` 디렉토리를 `$DATA/sun397/` 아래에 둡니다.
- 이 [링크](https://drive.google.com/file/d/1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq/view?usp=sharing)에서 `split_zhou_SUN397.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
sun397/
|–– SUN397/
|–– split_zhou_SUN397.json
|–– ... # a bunch of .txt files
```

### DTD
- https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz 에서 데이터셋을 다운로드하고 `$DATA`에 압축을 해제하여 `$DATA/dtd/`가 되도록 합니다.
- 이 [링크](https://drive.google.com/file/d/1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x/view?usp=sharing)에서 `split_zhou_DescribableTextures.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
dtd/
|–– images/
|–– imdb/
|–– labels/
|–– split_zhou_DescribableTextures.json
```

### EuroSAT
- `$DATA` 아래에 `eurosat/` 폴더를 생성합니다.
- http://madm.dfki.de/files/sentinel/EuroSAT.zip 에서 데이터셋을 다운로드하고 `$DATA/eurosat/`에 압축을 해제합니다.
- [여기](https://drive.google.com/file/d/1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o/view?usp=sharing)에서 `split_zhou_EuroSAT.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
eurosat/
|–– 2750/
|–– split_zhou_EuroSAT.json
```

### UCF101
- `$DATA` 아래에 `ucf101/` 폴더를 생성합니다.
- [여기](https://drive.google.com/file/d/10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O/view?usp=sharing)에서 `UCF-101-midframes.zip` 압축 파일을 다운로드하고 `$DATA/ucf101/`에 압축을 해제합니다. 이 압축 파일에는 추출된 비디오 중간 프레임들이 포함되어 있습니다.
- 이 [링크](https://drive.google.com/file/d/1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y/view?usp=sharing)에서 `split_zhou_UCF101.json`을 다운로드합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
ucf101/
|–– UCF-101-midframes/
|–– split_zhou_UCF101.json
```

### ImageNetV2
- `$DATA` 아래에 `imagenetv2/` 폴더를 생성합니다.
- https://github.com/modestyachts/ImageNetV2 GitHub 리포지토리로 이동합니다.
- https://s3-us-west-2.amazonaws.com/imagenetv2public/imagenetv2-matched-frequency.tar.gz 에서 matched-frequency 데이터셋을 다운로드하고 `$DATA/imagenetv2/`에 압축을 해제합니다.
- `$DATA/imagenet/classnames.txt`를 `$DATA/imagenetv2/`로 복사합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
imagenetv2/
|–– imagenetv2-matched-frequency-format-val/
|–– classnames.txt
```

### ImageNet-Sketch
- https://github.com/HaohanWang/ImageNet-Sketch 에서 데이터셋을 다운로드합니다.
- 데이터셋의 압축을 `$DATA/imagenet-sketch`에 해제합니다.
- `$DATA/imagenet/classnames.txt`를 `$DATA/imagenet-sketch/`로 복사합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
imagenet-sketch/
|–– images/ # n* 형식의 이름을 가진 1,000개의 폴더 포함
|–– classnames.txt
```

### ImageNet-A
- `$DATA` 아래에 `imagenet-adversarial/` 폴더를 생성합니다.
- https://github.com/hendrycks/natural-adv-examples 에서 데이터셋을 다운로드하고 `$DATA/imagenet-adversarial/`에 압축을 해제합니다.
- `$DATA/imagenet/classnames.txt`를 `$DATA/imagenet-adversarial/`로 복사합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
imagenet-adversarial/
|–– imagenet-a/ # n* 형식의 이름을 가진 200개의 폴더 포함
|–– classnames.txt
```

### ImageNet-R
- `$DATA` 아래에 `imagenet-rendition/` 폴더를 생성합니다.
- https://github.com/hendrycks/imagenet-r 에서 데이터셋을 다운로드하고 `$DATA/imagenet-rendition/`에 압축을 해제합니다.
- `$DATA/imagenet/classnames.txt`를 `$DATA/imagenet-rendition/`로 복사합니다.

디렉토리 구조는 다음과 같아야 합니다.
```
imagenet-rendition/
|–– imagenet-r/ # n* 형식의 이름을 가진 200개의 폴더 포함
|–– classnames.txt
```
