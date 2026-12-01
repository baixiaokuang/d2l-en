# Test a notebook with the Colab CLI

Run a local chapter notebook on a fresh Colab runtime. The T4 workflow checks the GPU model and executes a small CUDA calculation before running the notebook. Chapter 1 uses standard Python on the CPU, even on a GPU runtime, so its lesson outputs should match the CPU run. The notebook can be uncommitted.

## Set up the CLI

Run `colab version` in a terminal. If the command is missing, install it with `uv tool install google-colab-cli`. On first use, follow the Google sign-in prompt. The commands below were tested with Colab CLI 0.8.0 on macOS. [Official Colab CLI documentation](https://github.com/googlecolab/google-colab-cli#installation)

## Run one notebook

From the repository root, paste this block into Bash or Zsh. Set `runtime=T4` for the GPU test or `runtime=CPU` for the CPU test. Change `notebook` to test another chapter. The block prints the session name and the local output path before it starts.

```bash
(
  set -eu
  set -o pipefail
  runtime=T4
  notebook="docs/chapter1/chapter1_nlp_basics.ipynb"
  run_dir=$(mktemp -d "${TMPDIR:-/tmp}/happy-llm-colab-XXXXXX")
  session=${run_dir##*/}
  filename=${notebook##*/}
  output="$run_dir/${filename%.ipynb}_output.ipynb"
  cp "$notebook" "$run_dir/$filename"
  printf 'Session: %s\nExecuted notebook: %s\n' "$session" "$output"

  case "$runtime" in
    T4)  colab new -s "$session" --gpu T4 ;;
    CPU) colab new -s "$session" ;;
    *)   echo "Choose T4 or CPU" >&2; exit 2 ;;
  esac
  trap 'colab stop -s "$session"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  if [ "$runtime" = T4 ]; then
    colab exec -s "$session" --timeout 120 <<'PY' | tee "$run_dir/gpu-check.log"
%%python
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
name = torch.cuda.get_device_name(0)
print(f"GPU: {name}")
if "T4" not in name.split():
    raise RuntimeError(f"Expected a T4, got {name}")
value = (torch.tensor(6, device="cuda") * 7).item()
if value != 42:
    raise RuntimeError(f"CUDA multiplication returned {value}")
print("T4 CUDA check passed")
PY
    grep -Fxq 'T4 CUDA check passed' "$run_dir/gpu-check.log"
  fi

  colab exec -s "$session" -f "$run_dir/$filename" --timeout 120

  python3 - "$output" <<'PY'
import json
import sys
from pathlib import Path

cells = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["cells"]
code = [cell for cell in cells if cell["cell_type"] == "code"]
for number, cell in enumerate(code, start=1):
    for output in cell["outputs"]:
        if output["output_type"] == "error":
            sys.exit(f"FAIL in code cell {number}: {output['ename']}: {output['evalue']}")
print(f"Checked {len(code)} code cells for errors. Verify the lesson outputs below.")
PY
)
```

Colab writes the executed copy beside the temporary input. The exit trap releases the runtime on success or failure. Save the executed copy elsewhere if you want to keep it beyond the lifetime of the temporary directory.

On the verified T4 run, the probe printed `GPU: Tesla T4` and `T4 CUDA check passed`. It runs in a separate Python process on the same VM so its imports and variables do not affect the notebook. The shell checks for the success message before it starts the lesson.

## Verify the lesson outputs

For [Chapter 1](chapter1/chapter1_nlp_basics.ipynb), confirm that the CLI reaches `Executing cell 5/5`. Open the executed copy or read the terminal output and check these results:

| Example | Expected result |
| --- | --- |
| Segmentation | The full dictionary keeps `雍和宫` together. Removing the entry yields `雍 / 和 / 宫`. |
| Bag of words | The three sentences share seven vocabulary columns. Reversing “小林 帮助 小李” gives the same vector, `[1, 1, 1]`. |
| Bigram probabilities | After `看`, the model gives `荷花` 2/3 (66.7%) and `银杏` 1/3 (33.3%). |
| Word2Vec training pairs | CBOW uses `雍和宫` and `荷花` to predict `看`. Skip-gram emits the two pairs in the reverse direction. |

For another notebook, use its own code-cell count and expected results. Colab CLI 0.8.0 can return exit status 0 after a cell error and can leave execution counts empty. Use the CLI progress, saved outputs, and lesson checks together.

## Recover from a failed run

- **T4 allocation or CUDA check fails.** If `colab new` cannot allocate a T4, retry when one is available. If the VM starts but the probe fails, inspect `gpu-check.log` beside the temporary notebook for the device name or CUDA error. Count the T4 test as passed only when both the GPU check and the lesson checks succeed.
- **Cell error.** Find the reported cell in the executed copy, fix the source notebook, and rerun the block to test in a fresh session.
- **Missing file or package.** The runtime starts with its own filesystem. Include the lesson’s dependency and data setup in the notebook, or upload a required fixture with `colab upload -s "$session" LOCAL_FILE REMOTE_PATH` between `colab new` and `colab exec`.
- **Timeout.** `--timeout 120` allows 120 seconds without output. Increase it for a cell expected to be quiet for longer. A failed CLI command can still leave a partial output notebook.
- **Interrupted cleanup.** Run `colab sessions` and look for the session name printed at startup. If it is still active, run `colab stop -s NAME`, replacing `NAME` with that exact name.
