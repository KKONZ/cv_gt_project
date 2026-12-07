# Training on a GCP GPU VM

This walks through provisioning a GCP GPU VM, getting the code and SVHN data onto it,
and running the full data-prep + training pipeline there. The project code itself is
OS-agnostic (all paths are built with `pathlib`, nothing is hardcoded to Windows), but
the *shell commands* in this doc differ depending on where they run:

- **(local)** - runs on your own machine to control/talk to the VM. Shown in
  PowerShell syntax, since that's this machine's shell. `gcloud` itself behaves
  identically cross-platform; only line-continuation syntax differs (PowerShell uses
  a backtick `` ` ``, bash uses `\`) - the multi-line command below uses backticks.
- **(on the VM)** - runs inside the SSH session, on the VM's Linux OS, regardless of
  what OS you're SSH'ing in from. These are bash commands since the VM runs Linux.

## 1. Create the VM

Use a GCP **Deep Learning VM** image rather than a bare image - it comes with an
NVIDIA driver and CUDA preinstalled, which avoids manual driver setup. Pick a GPU
type based on budget and availability (GPU capacity fluctuates - see the
`ZONE_RESOURCE_POOL_EXHAUSTED` troubleshooting entry below if a given type isn't
available right now).

Verified against this project (`gcp-vertex-demo-515417`)'s actual quota: **`us-central1-a`**
has T4, V100, and L4 capacity, and the project already has quota=1 for each (no quota
increase request needed). A100 is physically available in that zone too, but this
project's A100 quota is currently 0 - request a quota increase first if you want one.

**V100 does not work out of the box with this image family**: it ships NVIDIA's
open-source kernel module, which doesn't support the V100's older Volta architecture.
T4 and L4 both work out of the box with no extra steps. V100 is still usable if you
specifically need it (e.g. it's the only type with capacity) - see the verified
proprietary-driver swap in the V100/open-driver troubleshooting entry below, which
requires an extra ~5-10 minutes of setup (install + reboot) that T4/L4 don't need.

```powershell
gcloud compute instances create cv-gt-trainer `                                     
     --zone=us-central1-a `
     --machine-type=n1-standard-8 `                                                         
     --accelerator="type=nvidia-tesla-v100,count=1" `
     --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 `
     --image-project=deeplearning-platform-release `
     --maintenance-policy=TERMINATE `
     --boot-disk-size=200GB
```

Note: GCP deprecated the old generic `-latest-` rolling image family names (e.g. the
`pytorch-latest-gpu` family no longer exists) in favor of explicit version-pinned
families. Verified current family as of this writing:
`pytorch-2-9-cu129-ubuntu-2204-nvidia-580` (PyTorch 2.9, CUDA 12.9, driver 580) - far
newer than our pinned `torch==1.10.0`, but that's fine per the CUDA-compatibility notes
below. If this family also 404s by the time you run this, list current options with
`gcloud compute images list --project=deeplearning-platform-release --filter="family~pytorch"`.

**T4 (cheapest, 16GB VRAM):**

**(local - PowerShell)**
```powershell
gcloud compute instances create cv-gt-trainer `
    --zone=us-central1-a `
    --machine-type=n1-standard-8 `
    --accelerator="type=nvidia-tesla-t4,count=1" `
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 `
    --image-project=deeplearning-platform-release `
    --maintenance-policy=TERMINATE `
    --boot-disk-size=200GB
```

**L4 (newer/faster, 24GB VRAM - note the different machine family):** L4 GPUs only
attach to the **G2** machine family, not N1 - this isn't an access/quota restriction,
it's a hard GCP pairing requirement. `g2-standard-8` gives the same 8 vCPUs as
`n1-standard-8` above, paired with 1 L4 (G2 machine types come with a fixed GPU count
per size tier):

**(local - PowerShell)**
```powershell
gcloud compute instances create cv-gt-trainer `
    --zone=us-central1-a `
    --machine-type=g2-standard-8 `
    --accelerator="type=nvidia-l4,count=1" `
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 `
    --image-project=deeplearning-platform-release `
    --maintenance-policy=TERMINATE `
    --boot-disk-size=200GB
```
With L4's extra VRAM (24GB vs. 16GB), the batch sizes in the training section below
can be pushed somewhat higher than the `128`/`64` guidance if you want the throughput.

(Both commands use `--boot-disk-size=200GB` - under that, GCP warns about poor I/O
performance, and we also need room for the SVHN tarballs, extracted images, and
generated datasets.)

SSH in once it's up:

**(local)**
```powershell
gcloud compute ssh cv-gt-trainer --zone=us-central1-a
```

Everything from here through step 7 happens inside that SSH session, on the VM.

**Remember to stop or delete the instance when you're done training** - GPU VMs bill
continuously while running, including idle time.

## 2. Get the code onto the VM

Cleanest option: push this repo to a GitHub remote and clone it on the VM.

**(on the VM)**
```bash
git clone https://github.com/KKONZ/cv_gt_project.git cv_gt_project
cd cv_gt_project
```

Alternative, directly from your local machine (no GitHub needed) - run this instead
of the `git clone` above, from a **new local** PowerShell window (not the SSH session):

**(local)**
```powershell
gcloud compute scp --recurse .\cv_gt_project cv-gt-trainer:~/ --zone=us-central1-a
```

## 3. Get the SVHN data onto the VM

Skip transferring from your laptop - download directly from the source on the VM
into `data/raw/` (the default location `data_prep/make_sample_data.py` expects):

**(on the VM)**
```bash
mkdir -p data/raw
cd data/raw
wget http://ufldl.stanford.edu/housenumbers/train.tar.gz
wget http://ufldl.stanford.edu/housenumbers/test.tar.gz
cd ../..
```

If you want to train on more data than the two curated samples support (see the
comparable-project numbers below), also grab the `extra` split:

**(on the VM)**
```bash
wget http://ufldl.stanford.edu/housenumbers/extra.tar.gz -P data/raw/
```
(`extra.tar.gz` isn't wired into `make_sample_data.py` yet - treat it as a future
addition if you need the dataset much larger than `train`+`test` alone provide.)

## 4. Set up the Python environment

This project's environment is pinned in `src/cv_proj.yml` (conda) / `src/requirements.txt`
(pip) - both list the exact same required packages. Conda is recommended since it
pins the exact Python 3.8.8 interpreter the project specifies, independent of
whatever Python the VM's base image ships.

### Install Miniconda (not preinstalled on this image family)

Unlike the older "Deep Learning VM" images, the current `pytorch-2-9-cu129-*` family
doesn't ship conda - it's just the NVIDIA driver, CUDA, and a system Python with
PyTorch already pip-installed. Install Miniconda first:

**(on the VM)**
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p $HOME/miniconda3
$HOME/miniconda3/bin/conda init bash
```
Then start a new shell so `conda` is on `PATH` (`conda init` only takes effect in new
shell sessions, not the current one):

**(on the VM)**
```bash
exec bash
```

Now create the environment:

**(on the VM)**
```bash
conda env create -f src/cv_proj.yml
conda activate cv_proj
```

Or with pip into an existing Python 3.8 environment:

**(on the VM)**
```bash
pip install -r src/requirements.txt
```

Verify PyTorch sees the GPU before going further:

**(on the VM)**
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Note: `tensorflow-gpu==2.5.0` was originally in both `cv_proj.yml` and
`requirements.txt`, but the conda package for that exact version only has a Windows
build (no linux-64 build was ever published for it, confirmed via Anaconda's package
API) - `conda env create` fails outright on Linux with `PackagesNotFoundInChannelsError`
until it's removed, which is why it's no longer listed in either file. Nothing in this
codebase imports or calls TensorFlow, so dropping it has no effect on training.

### Troubleshooting CUDA/GPU setup

- **`torch.cuda.is_available()` returns `False`**: this means the VM itself doesn't
  have a working NVIDIA driver, not a package-version problem - PyTorch wheels bundle
  their own CUDA runtime and only need the driver to be new enough (any current GCP
  driver qualifies, since drivers are backward-compatible with older CUDA toolkits).
  Check `nvidia-smi` runs and shows the GPU; if it doesn't, see the V100-specific
  issue immediately below before assuming it's a generic driver failure.
- **`nvidia-smi` fails with "couldn't communicate with the NVIDIA driver" specifically
  on a V100** (confirmed on `pytorch-2-9-cu129-ubuntu-2204-nvidia-580`): this image
  ships NVIDIA's **open-source** kernel module (`nvidia-580-server-open`), which only
  fully supports Turing-architecture GPUs and newer (T4, A100, L4, H100) - it lacks
  the GSP firmware integration needed for older datacenter GPUs like the V100 (Volta,
  2017). Confirm via `sudo modprobe nvidia` then `sudo dmesg | grep -i nvidia` - if you
  see `NVRM: ... does not include the required GPU [firmware]` referencing PCI ID
  `10de:1db1` (V100's device ID), this is it. `lsmod | grep nvidia` being empty despite
  `dpkg -l | grep nvidia` showing the module package installed is the telltale
  combination (package installed, but the probe fails at load time due to GPU
  incompatibility, not a missing/mismatched module). Preferred fix: use a T4 or L4
  instead of V100 on this image family - both are fully supported by the open module.

  **If you specifically need to keep the V100** (e.g. it's the only GPU type with
  actual capacity when T4/L4 are stocked out everywhere), swap to NVIDIA's proprietary
  driver instead of removing it, since V100 capacity tends to be available precisely
  because this driver incompatibility makes it unusable for most people. NVIDIA's R580
  branch is confirmed to be the last driver branch supporting Volta (V100) - the open
  kernel module build of it just doesn't include that support, the proprietary build does.

  **Use Google's official installer, not manual apt/dkms commands.** We initially
  fixed this by hand (`apt-get remove` the open module, `apt-get install
  nvidia-driver-580-server`) and it *appeared* to work, but `nvidia-smi` still failed
  identically afterward. Root cause: this image's kernel auto-updates across reboots
  (observed drifting from `6.8.0-1074-gcp` to `6.8.0-1077-gcp` within one session), so
  the manually-installed module kept going stale against a moving target, and a
  follow-up `dkms install --force` failed outright with "kernel headers ... cannot be
  found" for the new kernel version. Google's installer has a **binary mode**
  specifically to prevent this, by locking the kernel version instead of relying on
  DKMS to silently rebuild (and fail to rebuild) on every kernel update:

  **First, check for and unload the pre-loaded open module.** This image auto-loads
  the open-source NVIDIA module at boot by default, even on a fresh instance - it
  partially loads (registers in the kernel) but fails to actually drive the V100
  (consistent with the earlier `NVRM: ... does not include the required GPU` probe
  failure), and the installer refuses to run with any NVIDIA module already loaded,
  failing with `nvidia-installer.log` showing "An NVIDIA kernel module 'nvidia'
  appears to be already loaded ... (Answer: Abort installation)". This is expected on
  every fresh V100 instance with this image, not a one-off fluke - do this before
  running the installer, not just when it fails:

  **(on the VM)**
  ```bash
  lsmod | grep nvidia
  ```
  If that shows `nvidia` loaded (commonly with a nonzero reference count, e.g. `5`,
  held by the `nvidia-persistenced` background service), stop that service first so
  the module can actually unload:
  ```bash
  sudo systemctl stop nvidia-persistenced
  lsmod | grep nvidia
  ```
  Confirm the reference count (the second number after the module name) dropped to
  `0` - that means nothing's holding it open anymore. Then remove it with **`rmmod`,
  not `modprobe -r`**: `modprobe -r` looks the module up via the depmod/module-alias
  database and can fail with `FATAL: Module nvidia not found` even though `lsmod`
  clearly shows it loaded - `rmmod` removes an already-loaded module directly by name
  without that lookup, and works here once the refcount is 0:
  ```bash
  sudo rmmod nvidia
  lsmod | grep nvidia
  ```
  The last command should return nothing once it's successfully unloaded. If `rmmod`
  still reports the module in use, find what else has it open:
  ```bash
  sudo lsof /dev/nvidia* 2>/dev/null
  ```

  **(on the VM)** - now run the installer:
  ```bash
  curl -fSsL -O https://storage.googleapis.com/compute-gpu-installation-us/installer/v1.9.2/cuda_installer.pyz
  sudo python3 cuda_installer.pyz install_driver --installation-mode=binary --force-version 580.178.04
  ```
  **`--force-version` is required, not optional, for V100.** Without it, the installer
  defaults to the newest available driver (observed: 595.91.07), which has dropped
  V100 support entirely - it'll warn "Tesla V100-SXM2-16GB requires 580.xx" and refuse
  to use the GPU. `580.178.04` is the exact R580-branch version confirmed available on
  this image (R580 is NVIDIA's last driver branch supporting Volta/V100). If this
  specific patch version ever stops being offered, run
  `sudo python3 cuda_installer.pyz install_driver --help` to check the current accepted
  syntax/version format for `--force-version` before guessing a replacement.

  The installer commonly interrupts itself with a reboot partway through (documented
  behavior) - reconnect and run the **exact same command again** (including
  `--force-version`); it resumes. Repeat until it reports completion without
  triggering another reboot, then verify:
  ```bash
  nvidia-smi
  ```

  If you already went down the manual apt/dkms path and it's now in a broken,
  inconsistent state (mismatched DKMS-registered driver version vs. installed
  packages, as we hit), it's faster to delete and recreate the instance than to keep
  patching it - the official installer should be the *first* thing you run on a fresh
  V100 instance, not a follow-up to manual driver surgery.
- **`pip install -r src/requirements.txt` fails trying to find a `torch` wheel**:
  almost certainly a Python version mismatch - `torch==1.10.0` has no wheel for
  Python 3.10+, and many current VM base images default to a newer system Python.
  Use the conda path above (`python=3.8.8` is pinned in `cv_proj.yml`) instead of
  installing into the VM's default Python.
- **`conda env create` fails with `PackagesNotFoundInChannelsError: tensorflow-gpu=2.5.0`**:
  see note above - remove that line from `cv_proj.yml` (already done as of this writing).
- **`gcloud compute instances create` fails with a quota or availability error**:
  unrelated to this repo - new GCP projects often start with zero GPU quota in most
  regions (request a quota increase in the Console) and not every GPU type is
  available in every zone (try a different `--zone`).
- **`ZONE_RESOURCE_POOL_EXHAUSTED`**: the zone itself is just out of physical GPU
  capacity right now (T4 and L4 both seeing this a lot as of this writing - high
  demand) - this is transient, not a quota/config problem, confirmed by the error's
  `state:STOCKOUT` detail (a hardware-inventory issue, unrelated to which image you're
  booting). GPU quota is allocated at the **region** level, so any zone within
  `us-central1` shares the same quota=1 we verified; retry with a different zone in
  the same region (`us-central1-b`, `-c`, `-f`), a different region entirely (e.g.
  `northamerica-northeast1-c`, `us-west1-a` both confirmed to have T4/L4 hardware +
  quota), or add `--provisioning-model=SPOT --instance-termination-action=STOP` to
  draw from the separate Spot capacity pool. V100 capacity tends to be available
  precisely because it's incompatible with this image's driver by default (see the
  V100/open-driver entry above) and nobody else can use it either - fine to fall back
  to if you're willing to do the verified proprietary-driver swap there, but don't
  expect a plain `nvidia-tesla-v100` create command to work without it.

## 5. Curate the data and build the training datasets

All commands below run from the repo root, on the VM. `data_prep/make_sample_data.py`
defaults to `data/raw/train.tar.gz` / `data/raw/test.tar.gz` (matching step 3 above)
and curates `n-train`/`n-test` images into `data/sample_train/` and `data/sample_test/`:

**(on the VM)**
```bash
python data_prep/make_sample_data.py --n-train 2500 --n-test 500
```
Given the ~100x data-scale gap found against a comparable published project (which
used ~473,000 balanced training crops to reach 94-96% test accuracy - see
`report_scratch.txt`/project memory for the full citation), push `--n-train` well
beyond the defaults if GPU time allows - the whole SVHN train split has 33,402 images.

### Training on the full dataset (recommended now that you have a working GPU)

Use the entire train/test split instead of a small sample - no code changes needed,
just bigger numbers (train has 33,402 images, test has 13,068):

**(on the VM)**
```bash
python data_prep/make_sample_data.py --n-train 33402 --n-test 13068
```

Based on the crop-per-image ratio observed on our small dev sample (~6.2 crops/image
for train, ~5.5 for test - digitStruct ground-truth boxes plus auto-mined negatives),
this should yield roughly **~207,000 train crops / ~72,000 test crops** once you run
`make_classification_dataset.py` below - not quite the comparable project's ~473,000,
but a huge step up from our ~4,000-crop dev dataset, and closer still if you also pull
in `extra.tar.gz` (not currently wired into these scripts - a `--extra-tar` flag and a
third split would need to be added to `make_sample_data.py`/`make_classification_dataset.py`
if you want to push further).

**Time budget**: `make_classification_dataset.py` runs MSER on every image single-threaded
on CPU (not GPU-accelerated) at roughly 0.15-0.2s/image. At full scale that's
**~1.5-2 hours** for the combined train+test build - budget for this before training even
starts, and it's a good candidate to kick off and let run in the background while you do
something else, since it doesn't touch the GPU at all.

Build the crop-level classification dataset (positives from ground-truth digit boxes,
negatives auto-mined from MSER proposals) and the orientation-check dataset:

**(on the VM)**
```bash
python data_prep/make_classification_dataset.py
python data_prep/make_orientation_dataset.py
```

## 6. Train

Run from the repo root on the VM (these scripts resolve all their own paths via
`pathlib`, so they don't need to be run from inside `src/`).

### Sizing batch size and workers for a T4/L4

A T4 or L4 (16-24GB VRAM) has roughly 4-6x the memory of the ~4GB GPU this was
originally tuned against locally (where VGG16 at batch_size=32 used ~3.9GB) - scale
batch size up accordingly, and match `--num-workers` to the VM's actual CPU count
(`nproc`; `n1-standard-8`/`g2-standard-8` both have 8 vCPUs):

**(on the VM)**
```bash
nvidia-smi --query-gpu=memory.total --format=csv   # confirm actual VRAM
nproc                                                # confirm actual CPU count
```

**(on the VM)**
```bash
python src/cli.py train --model scratch --epochs 30 --batch-size 128 --num-workers 8
python src/cli.py train --model vgg16 --epochs 15 --batch-size 64 --num-workers 8
python src/train_orientation.py --epochs 20 --batch-size 64 --num-workers 8
```

These are deliberately moderate (2x the locally-validated sizes), not maxed out to
whatever fits in 16GB. Going much larger has two real costs beyond memory: very large
batches tend to converge to "sharper" minima that generalize worse (Keskar et al.
2016), and the "linear scaling rule" (Goyal et al. 2017) says learning rate should
scale roughly with batch size to keep training dynamics comparable - jumping batch
size 8x (e.g. to 256) without also raising `--lr` from its default `1e-3` risks
under-training relative to what was already validated at batch 32 locally. If you do
want to push batch size further, raise `--lr` proportionally rather than leaving it
at the default.

If VGG16 still hits a CUDA out-of-memory error even at these sizes, drop `--batch-size`
further (32, then 16). With the full ~207k-crop dataset, each epoch has far more
batches than our dev runs, so expect individual epochs to take meaningfully longer
even though the GPU itself is much faster - the `--validations-per-epoch`/`--patience`
early-stopping behavior below still applies the same way regardless of dataset size.

Useful flags on `cli.py train` (see `python src/cli.py train --help` for the full list):
- `--validations-per-epoch` (default 5) and `--patience` (default 10) control the
  early-stopping behavior - training stops once validation accuracy hasn't improved
  for `patience` consecutive checks, so an over-generous `--epochs` is safe to set.
- `--val-fraction` (default 0.15) - fraction of the **train** split held out as a
  genuine validation set, used only for early-stopping/checkpoint-selection. The
  **test** split (`data/classification/test`) is never touched during training at
  all - it's reserved exclusively for `evaluate.py` below, so reported test metrics
  are a true measure of generalization, not data the training loop already tuned to.
- `--num-workers` (default 4) - raise this if the VM has more CPU cores, to keep the
  GPU fed with data during augmentation/loading.
- `--max-train-samples` / `--max-val-samples` - subsample for a quick smoke test
  before committing to a long real run.

Checkpoints land in `checkpoints/{scratch,vgg16,orientation}.pt` (best validation
accuracy so far, overwritten as training improves).

## 7. Evaluate: accuracy, per-class precision/recall/F1, confusion matrix

Run this on the VM right after training, against the held-out test split - much
faster here than locally, and the GPU makes quick work of a full-dataset pass:

**(on the VM)**
```bash
python src/cli.py evaluate --model scratch
python src/cli.py evaluate --model vgg16
```
Prints overall accuracy, a per-class precision/recall/F1 table (via scikit-learn's
`classification_report`), and a full confusion matrix (rows=true label, cols=predicted)
as a plain text table - no extra plotting dependency needed. Use `--checkpoint` to
point at a specific `.pt` file if you want to compare checkpoints, or `--data-dir` to
evaluate against a different dataset.

## 8. Run predictions

**(on the VM, or locally if you've pulled a checkpoint back - see step 9)**
```bash
python src/cli.py predict --model vgg16 --image data/sample_test/images/1.png --save-vis out.png --correct-orientation
```
On Windows, the same command works identically in PowerShell (no line-continuation
needed here since it's short enough for one line).

## 9. Retrieve results and shut down

Pull the trained checkpoints back to your local machine - run this from a **local**
PowerShell window, not the SSH session:

**(local)**
```powershell
gcloud compute scp --recurse cv-gt-trainer:~/cv_gt_project/checkpoints .\checkpoints --zone=us-central1-a
```

Then stop (to resume later, still billed for disk) or delete (fully stop billing)
the instance:

**(local)**
```powershell
gcloud compute instances stop cv-gt-trainer --zone=us-central1-a
# or, if you're fully done with it:
gcloud compute instances delete cv-gt-trainer --zone=us-central1-a
```
