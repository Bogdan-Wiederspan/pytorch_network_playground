# pytorch_network_playground

PyTorch training framework for the HH → bbττ DNN. The python package lives in `src/bbTT`.

## 1. Get the code

Login to github, click _Fork_ and then _Create fork_. You now have a personal fork at
`github.com/YOUR-USERNAME/pytorch_network_playground`.

In your terminal go to the location where you want the code to live and write:
```bash
git clone git@github.com:YOUR-USERNAME/pytorch_network_playground.git
cd pytorch_network_playground
git remote add upstream git@github.com:Bogdan-Wiederspan/pytorch_network_playground.git
```

## 2. Create your config
To setup the project run.
```bash
source setup.sh
```
The first run creates `config.sh` from `config.sh.example` and stops.

Open `config.sh` and check:

| Variable | Meaning |
| --- | --- |
| `STORE_DIR` | Root for everything the framework writes (cache, models, tensorboard, evaluation, pictures). Default: `/data/dust/user/$USER/HH_DNN` |
| `CREATE_DIR` | `1` lets `setup.sh` create the directories under `STORE_DIR` (`mkdir -p`, safe to leave on), `0` skips it |
| `TRAINING_ROOT`, `ERA` | Where the preprocessed input data lives. Ask if you do not have access. |
| `VENV_ROOT`, `ML_ENV_CHOICE` | Directory containing the virtualenvs and their name. `ML_ENV_CHOICE` contains `${ML_SYSTEM}` (naf or maxwell), so both systems get separate virtualenvs. |

## 3. Install the python environment (once per system)
NAF and Maxwell have different GPU hardware and thus can run different CUDA builds.
Each version has its own requirement file (`sandbox/requirements_naf.txt`, `sandbox/requirements_maxwell.txt`) and its own virtualenv (`${VENV_ROOT}/{ML_ENV_CHOICE}_<system>`).
Run the install on each system you use; it detects the system from the hostname:

```bash
bash install_env.sh
# OR with the system given explicitly (naf or maxwell)
bash install_env.sh maxwell
```

The python of every virtualenv is downloaded by `uv` into `UV_PYTHON_INSTALL_DIR`, the system python is not used.
Each environment has its own version in `config.sh` (`NAF_PYTHON_VERSION`, `MAXWELL_PYTHON_VERSION`,
`EXPORT_PYTHON_VERSION`, `STATISTICAL_INFERENCE_PYTHON_VERSION`). `uv` itself lives in the small virtualenv
`${VENV_ROOT}/${SETUP_ENV}`, the first call of `install_env.sh` creates it with the system python.

The `.pt2` export needs the torch release of the framework that loads the model (`EXPORT_TORCH_VERSION` in
`config.sh`). If the virtualenv of your system has another torch (naf), create the export virtualenv once as well.
It is small (CPU torch, `sandbox/requirements_export.txt`) and only used by `bbtt-export`:

```bash
bash install_env.sh export
```

The statistical inference via fastli needs python 3.13, naf only has 3.9, and so it has a separate virtualenv (`sandbox/requirements_statistical_inference.txt`) with the version `STATISTICAL_INFERENCE_PYTHON_VERSION` from `config.sh`.
To install the environment use:
```bash
bash install_env.sh statistical_inference
```

## 4. Every new shell

```bash
source setup.sh # automatic system detection
# OR
source setup.sh maxwell # explicit system choice
# OR
source setup.sh naf
```

This activates the virtualenv of the current system, creates missing storage directories and adds the CUDA
libraries shipped with the pip packages (cudnn, nccl) to `LD_LIBRARY_PATH`, so training works even if the system
CUDA installation does not match the torch wheel.

It also loads the tab completion of the `bbtt-*` tools: `bbtt-train --<TAB>` lists the flags, fixed choices are
completed too. The completion is generated with `shtab` into `.setup/completion.bash` and renewed by `setup.sh`
whenever a file in `src/bbTT/cli` or `src/bbTT/tools` changed. In a child shell (e.g. `tmux` started after the
setup) run `source setup.sh` again to get the completion and `pdb_on` back.
## What you can do

The examples below show the minimal call for each script, `--help` lists all options.
Run them from `DNN_ROOT`.

### Train a model
Configure the model hyperparameters in `src/bbTT/configs/`.
Checkpoints are written to `${MODELS_DIR}/<save_model_name>_fold<k>_seed<s>.pt`, logs to `TENSORBOARD_DIR`.
```bash
cd ${DNN_ROOT}
bbtt-train -tn my_first_run -sn my_first_run -rc
```
A training consists of members: one member is one pair of fold and seed. The seed sets the initial weights and the
batch order. The split into training and validation is the same for all seeds of a fold (`training_config.split_seed`). `--fold` and `--seed` say which ones are
trained (default fold 0, seed 100), both accept comma separated lists and every pair is trained, one after another:
```bash
bbtt-train -tn my_first_run -sn my_first_run --fold 2 --seed 3          # one member
bbtt-train -tn my_first_run -sn my_first_run --fold 0,1 --seed 0,1,2    # 6 members
```
To train members side by side (e.g. one batch job per member) start one call per member with the same `-tn` and `-sn`.
Their curves end up in the same tensorboard run as `fold<k>/seed<s>`. Build the data cache once before the jobs
start, the jobs must not run with `-rc`.

`-tn` names the tensorboard run,
`-sn` the checkpoints (required, both are run names and not part of the config),
`-rc` rebuilds the preprocessed data cache (needed after changing the input data or the data config),
`-ns` skips writing the cache.

A checkpoint holds only state dicts (model, optimizer, scheduler) and the full config, so it is tied to the code
version it was written with. The `.pt2` export below is the code-independent artifact.

The checkpoint behaviour is set in `RecordConfig` (`src/bbTT/configs/record_config.py`):

| Option | Meaning |
| --- | --- |
| `validation_interval` | Iterations between two validation passes; checkpoints are judged once per validation. |
| `checkpoint_delta` | Minimum improvement of the validation loss to count as a new best. |
| `checkpoint_write_last` | Also write the state of every validation to `<name>_fold<k>_seed<s>_last.pt`. |
| `training_evaluation_interval` | The full pass over the training data is pure monitoring and costs ~4x a validation pass, so it only runs every n-th validation. |

Every member has two checkpoints. `<name>_fold<k>_seed<s>.pt` is the best one: the state with the lowest validation
loss. `<name>_fold<k>_seed<s>_last.pt` is the state of the last validation: where the training stopped. The last
iteration of a training is always validated, so the final state is in the last file and can become the best one.
When a checkpoint is written is decided by a criterion (`src/bbTT/checkpoint/criteria.py`), `CheckPoint` only writes.

The scheduler (`ReduceLROnPlateau`) is fed the best loss of the checkpoint, so checkpoint and scheduler
share one definition of "improvement".

### Resume a training
A training can be continued from its checkpoint. Only the fold and seed of the checkpoint are trained and the checkpoint
config is used, not the one in the code:
```bash
bbtt-train -tn my_first_run -r my_first_run --fold 0 --seed 100
bbtt-train -tn my_first_run -r my_first_run_fold0_seed100.pt   # the same checkpoint, given as file
```
`-r` names a checkpoint like `--checkpoint_src` does, see [Naming a checkpoint](#naming-a-checkpoint).

The resumed run writes under its own name, `<name>-resume-<hash>`, for both checkpoint and tensorboard; the
original checkpoint is never overwritten and stays an anchor for further experiments.
Pass `-sn` to choose the checkpoint name of the resume yourself, or `-cs <text>` to append a readable note to the name (the hash only
tells *that* the config changed, not what): `-cs longer` gives `<name>-resume-<hash>-longer`.

To take single values from the current code config instead of the checkpoint, name them with `-o` as dotted
paths. A whole sub config works as well:
```bash
# train longer than the checkpoint config says
bbtt-train -tn my_first_run -r my_first_run --fold 0 --seed 100 -o training_config.max_train_iteration
# replace the whole monitoring settings
bbtt-train -tn my_first_run -r my_first_run --fold 0 --seed 100 -o record_config
```
`--list-overrides` prints every path `-o` accepts together with its current code value and exits.
Some paths are protected and cannot be overridden: `model_building_config` defines the architecture the
checkpoint was written for, `dataset_config.eras` would change the train/validation split of the checkpoint.
Overriding anything in `loss_config` changes what the validation loss means, so the best-loss criteria of the
checkpoint are dropped and start fresh.

### Scan hyperparameters
`bbtt-train-scan` runs the same training once per set of overrides, one after another:
```bash
# 2 x 2 grid, check names and values first
bbtt-train-scan -sn lrscan --scan optimizer_config.lr=1e-3,3e-3 --scan optimizer_config.adamw.weight_decay=1e-1,1e-2 --dry-run
# explicit points instead of a grid, and one override shared by all points
bbtt-train-scan -sn lrscan --point optimizer_config.lr=1e-3 optimizer_config.max_grad_norm=1.0 --point optimizer_config.lr=3e-3 -o training_config.label_smoothing=0.1
```
`--scan PATH=V1,V2` gives the values of one path, several `--scan` form the cartesian product. Commas inside
brackets belong to the value (`--scan 'optimizer_config.adamw.betas=(0.9,0.98),(0.9,0.999)'`).
`--point` adds one explicit point, `--file` reads `grid`, `points` and `overrides` from a json file.
Every point is written under `<-sn>-<tag>`, the tag is built from the last path segment and the value
(`lrscan-lr1e-3-weight_decay1e-1`).

Before the first training starts, all points are checked; the scan stops with a message if
- a path does not exist or a value does not fit its field,
- two points get the same run name (they would overwrite each other's checkpoints), e.g. the same point twice or
  `optimizer_config.lr` and `scheduler_config.lr` in different points; give such points their own scan with another `-sn`.

`--dry-run` does only this check and lists the runs, `--print-commands` prints one `bbtt-train` call per point for a
batch system. With `-rc` only the first point of every data config rebuilds the cache, the following ones read it;
when the printed commands run in parallel, run that first command before the others.
A failing training aborts the scan.

### Train on the NAF batch system (HTCondor)
`condor/submit_training.sh` submits a training as HTCondor jobs, one job per member (fold, seed). Run it on a NAF login node after `source setup.sh`.
The current state of `src/` (configs and uncommitted changes included) is copied into the job directory
`${STORE_DIR}/condor/<name>` and all jobs train with this copy.
Editing the configs after a submission does not change queued or running jobs,
so several trainings can be prepared one after another: adapt the configs, submit, adapt the configs, submit, ...

```bash
bash condor/submit_training.sh my_first_job                    # fold 0, seed 100; 1 GPU, 4 CPU, 12 GB, 24 h
bash condor/submit_training.sh --fold 0,1,2,3,4 --seed 100,101,102,103,104 my_ensemble   # 25 jobs side by side
bash condor/submit_training.sh --resubmit --fold 2 --seed 103 my_ensemble                # one failed member again
bash condor/submit_training.sh --gpus 0 --cpus 8 --runtime 48 my_cpu_job
bash condor/submit_training.sh my_job -- -rc                   # arguments after -- are passed to train.py
bash condor/submit_training.sh lr_1e-3 -- -o optimizer_config.lr=1e-3   # scan without editing the configs
bash condor/submit_training.sh --help                          # all options
condor_q                                                       # status of your jobs
```

Things to know:
- `<name>` names the job directory, the tensorboard run (`-tn`) and the checkpoints (`-sn`); `--save-model-name` sets another checkpoint name.
  The submission is refused if a checkpoint or another job directory already has one of the members
  (same checkpoint name, a `-cs` suffix included, same fold and seed). So more seeds can be added later
  under another `<name>` with the same `--save-model-name`. Job directories without `members.txt` block the whole name.
- `--fold` and `--seed` are comma separated lists, every pair is one member with its own job. All members share
  the code copy, the checkpoint name and the tensorboard run. They are not allowed after `--`.
- `--resubmit` submits members of an existing job directory again, with the same code copy, resources and arguments.
  The training starts from scratch, the old output is kept as `logs/fold<k>_seed<s>_old_<date>.out/.err`.
  It does not check whether the old job of the member still runs, look at `condor_q` first.
- Jobs do not write the data cache (`-ns`), since parallel jobs would write the same files at the same time.
  Fill the cache once before, by an interactive training or one job with `--save-cache`, then submit the others.
- A job with a requested GPU aborts if torch does not see one, instead of silently training on the CPU.
- Job output is written to `logs/fold<k>_seed<s>.out`/`.err` in the job directory, `job.log` contains the HTCondor events of all jobs including the used memory.
  `git_state.txt` and `git_diff.patch` record which code was used.
- Set `CONDOR_JOB_ROOT` (e.g. in `config.sh`) to put the job directories somewhere else.

### Naming a checkpoint
`--checkpoint_src` (`bbtt-evaluate`, `bbtt-export`, `bbtt-checkpoint-info`) and `--resume` (`bbtt-train`) read
their value the same way:

| value | meaning |
|---|---|
| `my_first_run` | training name: `${MODELS_DIR}/my_first_run_fold<k>_seed<s>.pt` for every pair of `--fold` (default fold 0) and `--seed` (required) |
| `my_first_run_fold0_seed100.pt` | one checkpoint file in `${MODELS_DIR}` |
| `/some/dir/my_first_run_fold0_seed100.pt` | exactly this file |

A value ending in `.pt` is a file, everything else a training name. A file brings its own fold and seed (stored in the
checkpoint); a differing `--fold` or `--seed` is reported and ignored. A training name has no default seed, which
member is loaded must be said explicitly. Checkpoints written before the seed was part of the name
(`<name>_fold<k>.pt`) are given as file. Dots in a training name are written as `p`
(`weight_decay0.1` -> `weight_decay0p1`), when the checkpoint is written and when it is looked up.

A training name stands for the best checkpoint of a member. With `--last_checkpoint` it stands for
`<name>_fold<k>_seed<s>_last.pt`, the state of the last validation. Exports and scores made from it carry `_last`
in their name too, so they do not overwrite the ones of the best checkpoint. A file is the one it is, the flag is
reported and ignored. With `--resume` the flag continues a training where it stopped.

### Evaluate your model
A trained model is saved in a checkpoint.
To evaluate it on either "test", "training" or "validation" set use `bbtt-evaluate`.
Every member (fold and seed) is evaluated by its own checkpoint. Scores are saved to
`<save_dst>/<data hash>_<name>_fold<k>_seed<s>_<split>.pt`, one file per member and split. `--save_dst` is a directory: relative paths are placed in `${EVALUATION_DIR}` (the default), absolute paths are used as is.

```bash
bbtt-evaluate --checkpoint_src my_first_run --fold 0,1,2 --seed 100 --evaluate_on test --batch_size 4096 --save_dst my_first_run  # -> ${EVALUATION_DIR}/my_first_run/<data hash>_my_first_run_fold0_seed100_test.pt, ..._fold1_seed100_test.pt, ..._fold2_seed100_test.pt
```
`--fold`, `--seed` and `--evaluate_on` accept comma separated lists, e.g. `--fold 0,1,2`. `--num_threads` limits the torch
threads if the machine is shared.

#### Evaluate on a foreign data set
By default a checkpoint is evaluated on its own cache. `--data_src` names another data set instead, a directory:
a relative path is looked up in `${CACHE_DIR}`, an absolute path is used as is. A foreign data set is only read,
nothing is built or changed in it. The data hash in the file name is replaced by `--data_name`, which is required then.

```bash
bbtt-evaluate --checkpoint_src my_first_run --fold 0,1,2 --seed 100 --batch_size 4096 --data_src other_set --data_name other  # -> ${EVALUATION_DIR}/other_my_first_run_fold0_seed100_test.pt, ...
```
The data is read through a translator (`--translator`, default `identity`). A translator loads one fold of one era and
returns it in the layout of the own cache, `{uid: {column: tensor}}` with the column names of this framework.
The pipeline does the rest the same way for every data set:

- the data set must hold every feature of the checkpoint config and the base columns (`event_id`,
  `normalization_weights`, `product_of_weights`, `mask_at_least_1_bjet`, `mask_at_least_2_bjet`, `mask_di_tau`,
  `mask_di_bjet`), a missing column is an error that names it. Other columns are ignored.
- only the events with `event_id % k_fold == fold` are kept, so a translator may return all events for every fold.
- the features are stacked in the order of the config, events with NaN are dropped and the evaluation mask is built.

`identity` translates nothing: it reads `<data_src>/<era>/k<k_fold>_fold<fold>.pt`, the layout of the own cache.
An own translator is a file in `src/bbTT/data_handling/loading/`. Copy `identity.py`, it is the example:

```python
@register_translator("my_set")
class MySetTranslator(LoaderTranslator):
    rename = {"b1_px": "bjet1_px", "evt": "event_id"}  # name in the data set -> name in this framework
```
`rename` is enough when the data set has the layout of the own cache and only columns are named differently.
For everything else overwrite `load_fold(era, fold, k_fold)`, e.g. another file layout or columns that are calculated.
Every file in that directory is imported by `bbtt-evaluate`, so the translator is found by its name.
The files are ignored by git, except `loader.py` (template and registry) and `identity.py`.

```bash
bbtt-evaluate --checkpoint_src my_first_run --fold 0 --seed 100 --batch_size 4096 --translator my_set --data_src /abs/dir/set --data_name my_set
bbtt-evaluate --checkpoint_src my_first_run --fold 0 --seed 100 --batch_size 4096 --translator swap_bjets --data_name swapped_bjets  # no --data_src: the own cache, read through the translator
```
The split is the same rule on every data set: the test fold is `event_id % k_fold`, the other events are split into
training and validation by their position inside every era, fold and process. On a foreign data set `training` and
`validation` are the events of the training only if it holds the same events in the same order as the own cache,
e.g. swapped columns. With other datasets they are just the same shares, the network has seen none of these events.

### Asimov significance of the scores
`bbtt-asimov` reads one score file of `bbtt-evaluate` and prints the Asimov significance per bin and in total.
The hh score is counted in hard bins, without kernels. The yields are built like in the Asimov training:
all events of the file give the shape, and every process type is scaled to its weight of the evaluation space.

```bash
bbtt-asimov --scores my_first_run/<data hash>_my_first_run_fold0_seed100_test.pt --binning logit --num-bins 10
```
`--scores` is relative to `${EVALUATION_DIR}` or absolute, the file must be written with the head `probabilities`.
`--binning` spaces the edges like a binned model does (`linear` or `logit`), `--asimov-mode` picks the formula
(`approximation`, `no_unc`; `full` is not built yet). The file holds only one split, `--yield-scale` brings its
yields up to all events: a test fold of `k_fold = 5` is one fifth of the events, so the default is 5.

### Export to .pt2

Export a checkpoint to torch-export (`.pt2`) with a dynamic batch dimension.
This is necessary when running the model with "Columnflow".
A `.pt2` file can only be loaded by the torch release it was written with, so `bbtt-export` checks
`EXPORT_TORCH_VERSION` from `config.sh` first. If the active virtualenv has that release, the export runs there.
If not, it restarts itself under `EXPORT_PYTHON`, the python of the export virtualenv (see section 3).
If the release is wrong there as well, it aborts and nothing is exported.
The export is written next to the checkpoints as `${MODELS_DIR}/<name>_fold<k>_seed<s>.pt2`.

```bash
bbtt-export --checkpoint_src my_first_run --fold 0,1 --seed 100
bbtt-export --checkpoint_src my_first_run_fold0_seed100.pt
```
With `--ensemble` the seeds of a fold are exported as one model: every member is evaluated and the mean of their
probabilities is the last step of the exported graph. Inputs and output shape are the ones of a single model.
The file is named after its members, `${MODELS_DIR}/<name>_fold<k>_seeds<a>-<b>-....pt2`:
```bash
bbtt-export --checkpoint_src my_first_run --fold 0,1 --seed 0,1,2 --ensemble  # -> ..._fold0_seeds0-1-2.pt2, ..._fold1_seeds0-1-2.pt2
```
The ensemble of fold `k` must only be evaluated on its test fold, the events with `event_id % k_fold == k`:
all its members were trained and validated on the other events.
A model's forward always returns logits; the heads it offers (`logits`, `probabilities`, and `binned` for binned
models, see `BaseModel.HEADS`) are mappings of them. `--head` selects which one the exported graph returns
(default `probabilities`), `--add_activation` appends an extra activation on top, which only makes sense on the
`logits` head and is logged as warning otherwise. The same `--head` option exists for `bbtt-evaluate`.

### Tensorboard
All plots created in the training can be looked up with "Tensorboard".
Besides losses and plots the run logs the model internals once per validation under `MonitoredBlocks/`:
weight and bias norms and weight histograms of the linear layers, BatchNorm running statistics, the embedding
geometry (distance and cosine per token pair) and the LBN weights.

When your setup is on a remote side, you need to setup an ssh connection with the same port as Tensorboard.

So run the following code after being on a machine connected via -L option like:
```
ssh -L 18090:localhost:8080 naf-cms17
```
This reroutes on the naf the port 8080 to your Local Host port 18090.
Thus your Tensorboard would be started like this:
```bash
tensorboard --logdir "${TENSORBOARD_DIR}" --port 8080
```

Hint: You can occupy the same port multiple times.

## Debugging
`setup.sh` provides two shell functions that drop you into a debugger whenever a python script crashes with an
uncaught exception, at the line where it happened and with all local variables available:

```bash
pdb_on          # IPython shell (default), alternatives: pdb_on pdb / pdb_on ipdb
pdb_off         # back to normal tracebacks
```

Nothing in the code needs to change; the hook works through `PYTHONPATH` and `.setup/sitecustomize.py`.

## Working with git

Push your changes to your fork:

```bash
git add ...
git commit ...
git push
```

Pull in changes from upstream (then `git push` to update your fork, or "sync" the fork on github.com):

```bash
git pull upstream main
```

Open a pull request to the original repo with the _Contribute_ button on github.com.
