# Vision-language response profile review experiments

The main detector is the submitted 43-feature response profile and MLP. It uses
the original 70 prompts in seven categories, graph and diffusion features,
clean reference residuals, and three weak transformations. The frozen encoder,
clean-only reference fit and whitening, paired BCE and margin loss, and four
views remain the main configuration. Feature subsets, prompt variants, fusion
weights, and the generative VQA gate are separate measurements.

## Setup and single-command run

On Linux, start Bash if your login shell is csh or tcsh. Use Python 3.11 or 3.12,
Git, tmux, and a CUDA-compatible NVIDIA driver. The CUDA 12.8 wheels support the
RTX 5090 and H100.

    python3 -m venv .venv
    .venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

On TSAI:

    tmux new-session -d -s vlm-review 'bash run_server.sh tsai'

On CIC:

    tmux new-session -d -s vlm-review 'bash run_server.sh cic'

Run the same tmux command after a stopped session has exited. On a single
machine, run the entire plan with bash run_server.sh all. To inspect a shard,
run .venv/bin/python revision_runner.py --plan --shard tsai or substitute
cic. Before an unfinished job, the runner compares visible GPUs with enough
free VRAM. It requires 24 GiB for Meta CLIP 2 and 8 GiB for the other jobs.
Among eligible devices it chooses the lowest of the combined compute and
VRAM load (the larger of those two percentages). If utilization is unavailable,
it chooses the eligible device with the most free VRAM. Set CUDA_DEVICE_INDEX
only to restrict the runner to one visible device. If no device has enough
free VRAM, the runner defers the job and continues through the shard. The
server launcher keeps the tmux run open and retries only the deferred jobs
every 60 seconds. Stop with Ctrl+C to save progress and exit. The results file
tracks these jobs under deferred and shows waiting_for_gpu when the queue is
paused for memory.

Completed jobs, fitted MLPs, extracted
features, and image batches are reused on resume. Both machines can continue
after SSH disconnects. Run tmux attach -t vlm-review to watch. Detach with
Ctrl+B, then D.

Use one process per output shard. Each machine writes a single result file in
outputs/<shard>/results.json, with an atomic backup and a progress log in the
same directory. After copying both JSON files to one machine, run:

    python revision_runner.py --merge results_tsai.json results_cic.json

The merge rejects duplicate jobs, reports missing entries, and computes mean
and sample standard deviation from available seeds. Keep dataset and model
caches between restarts. Set REPRODUCTION_DATA_DIR, HF_HOME, and TORCH_HOME
to local persistent storage if desired. Image batch caches can occupy
hundreds of GB. A CLI exit code of 2 means runnable jobs finished and some replay
jobs still need inputs. Exit code 3 means some jobs failed. The runner records
those errors, attempts the other jobs, and retries failures on restart.
Exit code 4 means jobs were deferred for VRAM when the Python runner ran
without the --wait-for-gpu flag.

## Experiment order

| Stage | Measurements |
|---|---|
| A | All 16 combinations of the four feature groups on CIFAR-10, raw normalized image embedding with the same MLP as a no-prompt-feature comparator, Shapley and pairwise interaction summaries, validation-selected fusion scaling, three prompt variants, and Meta CLIP 2 on all three datasets. A separate universal replay uses supplied images. |
| B | PGD-calibrated MSP, KNN, Mahalanobis, KDE, LID, and a two-squeezer Feature Squeezing adaptation against common examples. SigLIP 2 transfer on CIFAR-10 and STL-10. Clean false positives under brightness, resizing, noise, and the other datasets. SmolVLM generation on VizWiz measures a frozen input gate's answer accuracy, coverage, and utility. Paired perturbed VQA is a separate replay. |
| C | Batch size one latency and throughput for MSP, KNN, Mahalanobis, KDE, one-view and four-view response profiling, with the same test detector metrics for the latter two. The VQA measurements from B also answer C. |
| D | Submitted attack-specific and PGD transfer matrices on all three datasets and backbones, plus MSP. Separate FMN-L2 and the four AutoAttack components plus the full ensemble on each dataset with ViT-B/16. Separate quickgelu geometry comparison and detector-specific replay on CIFAR-10 and STL-10. |

All stages run seeds 44, 43, and 42 between the two machines. First split the
official labeled pools 70/15/15, then randomly draw exactly floor(10%) from each
split, once per dataset and seed. All compared methods and attacks reuse those
indices. This gives train/validation/test counts of 4200/900/900 for CIFAR-10,
910/195/195 for STL-10, and 7700/1650/1650 for Tiny-ImageNet. VizWiz uses 431
questions sampled from its labeled validation partition per seed as a
downstream evaluation. The VQA gate is trained on CIFAR-10 and has no VizWiz
training or validation fit.

The submitted matrix retains the Tiny-ImageNet iterative fallback as a
separately labeled setting. The component study uses the real ensemble and
individual attacks for Tiny-ImageNet. The pixel-space convention applies to
all datasets. For CW-L2, the classifier-only benchmark uses the stated
200 steps, 0.005 learning rate, confidence 10 and c=5 in Foolbox, with a single
outer iteration. The minimum norm study uses FMN-L2 as a distinct test.
Outputs include classification accuracy, success rates conditioned on
initially correct predictions, and detection on the successful pairs.
Thresholds and tunable geometry settings use validation data. Geometry
reference banks use only the selected clean training subset. MSP chooses score
direction and threshold on validation. Feature squeezing chooses a validation
threshold on the maximum L1 probability change after 5-bit quantization and
2x2 median smoothing.

Meta CLIP 2 uses the QuickGELU activation expected by its pretrained weights.
Older Meta CLIP 2 results are retained under superseded_jobs. The corrected
runs use separate caches and are the ones included in the summaries.

The quickgelu comparison uses OpenAI weights because the submitted paper did
not identify a checkpoint. Its fresh classifier-only measurements use matched
attack-specific calibration splits. Detector-specific replay reports separately
identified inputs and requires separate artifacts for every detector. Any
claim about attacker access, budgets, optimization, or strength depends on
the recorded provenance. The clean and adversarial inputs are paired by
original dataset index.

## Replay inputs and interpretation

Set REVIEW_INPUT_DIR or supply --inputs. With no overrides the root is
benchmark_inputs/. Run python revision_runner.py --export-splits inputs/split_indices.json to export
all canonical sample IDs without loading the datasets. The runner marks missing inputs as blocked and keeps
running available jobs. It rechecks blocked jobs on restart.

    universal/<dataset>/<backbone>/seed_<seed>/test.pt
    vqa/vizwiz/SmolVLM-500M-Instruct/seed_<seed>/test.pt
    detector_aware_<pgd|cw|flow>/<dataset>/ViT-B-16-quickgelu/seed_<seed>/<detector>/test.pt

A tensor file contains an NCHW images tensor of pixel values in [0, 1] or
uint8, and an indices tensor of original indices in exact split order.
Use the model's preprocessed spatial dimensions for classifier benchmarks.
For VQA use RGB 384x384 and the fixed sampling in review_vqa.py. The
matching .json file must have nonempty source, target, and protocol
strings. Record the checkpoint, input budget, threat model, and the origin
of the evaluated inputs. Detector names are response_profile, KNN,
Mahalanobis, KDE, and LID. Inputs are checked for alignment and
provenance presence. These checks cannot establish that a supplied example was
optimized under the described threat model.

The VQA path keeps the original CLIP detector as an input gate before answer
generation. It checks use in an end-to-end generative system. The VQA study
reports that integration separately from the backbone comparisons. Clean
out-of-domain false positives are reported directly.

## Method details and related comparisons

The 70 prompts and their order are in Detection/Pretraining/Anchors.py.
The categories span animate subjects (animals, people, plants), human-made
objects (vehicles and objects), food, and environments (scenes). The prompt
sensitivity study tests reduced counts, a wording change, and removal of one
category. The graph uses top-8 nonnegative cosine neighbors, symmetric union,
and the unnormalized Laplacian. ARF shrinkage is 0.20. The four views use the
original, a one-pixel circular shift on both axes, 3x3 Gaussian blur with
sigma 0.7, and 0.99 contrast with respect to each channel mean. Clean training
variance regularizes whitening by 0.001. The 256/128/64 MLP uses
ReLU and dropout 0.25/0.20/0.10, Adam with learning rate 0.0002 and weight decay
0.0001, 30 epochs maximum, early stopping patience 6, and a paired margin
of 1 with weight 0.001. Validation ROC-AUC selects the checkpoint and
validation F1 selects the detection threshold. Fusion scaling is applied
after whitening and is a separate ablation.

SPRAD, [A4D](https://arxiv.org/abs/2606.30342), and [Multi-Shield](https://github.com/FrancescoVillani/Multi-Shield)
all use image-text similarity for detection. A4D uses a zero-shot CLIP detector
independent of the target classifier. Multi-Shield checks alignment with a
separate unimodal classifier's prediction. SPRAD learns a detector from
paired training examples using category, graph, reference, and stability
statistics. This repository compares the submitted geometry baselines, MSP,
and a [Feature Squeezing](https://arxiv.org/abs/1704.01155) adaptation. A4D and
Multi-Shield are discussed as related methods.

Model and benchmark sources include [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), [Meta CLIP 2](https://github.com/facebookresearch/MetaCLIP),
[SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct),
[VizWiz](https://vizwiz.org/tasks-and-datasets/vqa/), [Foolbox](https://foolbox.readthedocs.io/en/stable/modules/attacks.html),
and [AutoAttack](https://github.com/fra31/auto-attack).
