# LFA: Efficient Transfer Learning driven by Layer-wise Features Aggregation

Executable code for "Efficient Transfer Learning driven by Layer-wise Features Aggregation"

In this study, we propose a novel approach called Layer-wise Feature Aggregation (LFA), which utilizes features from all layers of a pre-trained model with instance-specific importance.
First, LFA captures hierarchical features from low-level to high-level, enabling the extraction of richer and more general features; therefore, it significantly improves the performance in domain shift and few-shot learning. 
Second, LFA requires optimization only on top of large pre-trained models. Therefore, LFA optimization is efficient because it does not require back-propagation through the model. 
LFA is a new efficient transfer learning approach with improved performance and efficiency. 

---
# Approach

![structure](images/structure.png)

---
# Main Contributions
- We introduce the Layer-wise Feature Aggregation (LFA) method, a novel approach that significantly mitigates the computational burdens commonly associated with the fine-tuning of pre-trained models.
- We empirically validate that the LFA method excels in handling both domain and distribution shifts, thereby establishing its versatility and applicability for a broad spectrum of machine learning tasks.
- We establish the critical importance of our holistic aggregation approach by validating its efficacy across a various experiments.

---
# Results

![conclusion](images/fixed_figure4.png)

The image depicts an elephant from the PACS dataset. but the LinearProbing CLIP model misclassifies it as a horse. Observing the activation proportion when applying our methodology, we note that the last layer exhibits the highest activation. However, a model utilizing only the features of the last layer classifies this picture as a giraffe, correctly predicting it as an elephant only when all layers are used.

![score](images/domaingenalization.JPG)

The best scores are bolded, and the second-best scores are underlined. CLIP + LFA demonstrates superior performance compared to DPLCLIP, DeiT, and HViT across VLCS, PACS, and OfficeHome datasets. Additionally, the average of our results showcases the best overall performance.

![efficiency](images/efficiency.JPG)

\* indicates that experiments were conducted with a batch size of 8 due to memory constraints. In our model with LFA, peak memory usage is slightly higher than LinearProbing CLIP but still lower than CLIP + DPL and CLIP + QLoRA. Despite the trainable parameters, training and inference times remain as short as those of LinearProbing CLIP, demonstrating that our model is both lightweight and efficient while improving generalization performance.

---
# Usage

## 설치

### 파이썬 라이브러리
- PyTorch 라이브러리를 설치합니다. ([pytorch.org](https://pytorch.org/))
- 아래 명령어로 나머지 의존성을 설치합니다.
```sh
pip install -r requirements.txt
```

## 데이터 준비

### Domain Generalization (DG) 태스크를 위한 DomainBed 벤치마크 데이터셋
> 💡 이 내용은 [DPLCLIP](https://github.com/shogi880/DPLCLIP/blob/master/README.md) 공식 레포지토리에서 가져왔습니다.

```sh
python -m domainbed.scripts.download --data_dir /path/to/your/datasets --dataset pacs
```
참고: 다른 데이터셋(예: `vlcs`, `office_home`, `terra_incognita`)을 다운로드하려면 `--dataset pacs` 부분을 변경하십시오.

### Few-shot 태스크를 위한 11개 데이터셋
> 💡 이 내용은 [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md) 공식 레포지토리에서 가져왔습니다.

[docs/DATASETS.md](docs/DATASETS.md) 파일의 안내에 따라 모든 데이터셋을 준비해 주십시오.

## 학습 및 평가

### Domain Generalization (DG)
자세한 학습 및 평가 방법은 [domain_generalization/readme.md](domain_generalization/readme.md) 파일을 참고해 주십시오.

### Few-shot Learning
자세한 학습 및 평가 방법은 [few_shot/readme.md](few_shot/readme.md) 파일을 참고해 주십시오.

---
# Acknowledgement

- Thanks for open-sourse codebase from [DPLCLIP](https://github.com/shogi880/DPLCLIP).
- Thanks for open-sourse codebase from [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning).

---
# Citation
If you use our work, please consider citing:
```

```
