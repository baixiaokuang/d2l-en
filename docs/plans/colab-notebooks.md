# Colab notebook plan

## TL;DR

- The book has **191 Colab notebooks**, one beside each chapter Markdown file. The 21 main chapters account for 166, the two appendices for 21, and the preface, installation, notation, and references for one each.
- The notebooks use PyTorch for framework-specific examples. The nine recommender-system lessons that previously supplied only MXNet code have PyTorch implementations.
- All three pilots passed on Colab before the remaining notebooks were generated.

## Colab pilot results

The tests ran on December 1, 2026, using Colab CLI 0.8.0. Each pilot had its own runtime. To repeat the Data Manipulation test, set `notebook=chapter_preliminaries/ndarray.ipynb` and `runtime=CPU` in the copied runbook. For Matrix Factorization, set `notebook=chapter_recommender-systems/mf.ipynb` and `runtime=T4`. Use the lesson checks below with the executed copy. [Colab testing runbook](../testing-notebooks-with-colab.md)

| Pilot | Runtime | Verified result |
| --- | --- | --- |
| [Preliminaries overview](../../chapter_preliminaries/index.ipynb) | CPU | The notebook contains only Markdown. It rendered to HTML on the VM with all seven section links in book order. |
| [Data Manipulation](../../chapter_preliminaries/ndarray.ipynb) | CPU | All 24 code cells ran. Broadcasting produced `[[0, 1], [1, 2], [2, 3]]`, reassignment changed the tensor’s identity, and in-place addition preserved it. |
| [Matrix Factorization](../../chapter_recommender-systems/mf.ipynb) | Tesla T4 | The CUDA probe passed and all seven code cells ran. On 99,057 MovieLens training ratings and 943 held-out ratings, test RMSE fell from 1.936 to 1.041 over 20 epochs. The model plotted the metrics and predicted 2.61 for user 20 and item 30. |

## Book-wide verification

All 191 files passed `nbformat` validation. Each notebook has a launch link to its path on the fork. Checks resolved the book’s cross-notebook links, cell anchors and referenced figures against the checkout. All 52 prose-only notebooks rendered in a browser, including the 488-entry bibliography. MathJax rendered 1,397 expressions without an error.

Of the 139 executable notebooks, 104 completed their original workloads, 30 passed smaller training or data runs, and five device-specific lessons passed their CPU paths. These counts combine local and hosted execution. The hosted tests included 24 CPU notebooks beyond the pilots, covering both softmax regression implementations, the two reinforcement learning algorithms, Gaussian process inference, and the banana object-detection dataset.

The longer tests used the following workloads. The generated notebooks retain the lesson settings.

| Lessons | Verification workload |
| --- | --- |
| Modern convolutional networks, LeNet, Vision Transformer, dropout and MLP implementation | One training batch and one validation batch on real Fashion-MNIST images for each model. |
| Five hyperparameter optimization lessons | Real Fashion-MNIST subsets, including Syne Tune subprocess trials and their reported metrics. The tuning objective also completed a full-data epoch. |
| DCGAN | Two training epochs on 64 images from the Pokémon dataset. |
| Four NLP application models | One training epoch on 64 real training examples and evaluation on 16 held-out examples per model. The tests used the published embeddings or pretrained BERT checkpoint. |
| Image augmentation, fine-tuning, SSD and learning-rate scheduling | Training and evaluation on subsets of CIFAR-10, Hot Dog, banana detection and Fashion-MNIST. The scheduler test exercised all five schedules. |
| Kaggle Dog Breed Identification | One training epoch on a quarter of the demo training set produced ten normalized dog-breed probability vectors. The full CPU training cell exceeded the seven-minute test limit. The separate Kaggle CIFAR-10 notebook completed its original 20-epoch demo and wrote all five predictions. |
| Semantic segmentation, fully convolutional networks and neural style transfer | The segmentation tests used on-disk VOC-format fixtures. Style transfer performed ten optimization steps on the book images with an untrained VGG19. Full VOC training and the pretrained VGG19 result remain unverified. |
| Device and multi-GPU examples | The CPU paths completed. Sections that compare two CUDA devices require a multi-GPU runtime for their timing results. |

## Regeneration

The generator uses Python 3.9 or later and the standard library. From the repository root, run `python3 tools/generate_colab.py --pilots` for the pilots or `python3 tools/generate_colab.py --all` for the book. Run `python3 tools/generate_colab.py --all --check` to verify that every notebook matches the current generator and Markdown source. The generated files omit execution outputs. The Colab CLI can test a local notebook before its GitHub launch link is published.

## Notebook inventory

Create a sibling notebook with the same filename stem for every Markdown page under the chapter directories in the [book’s table of contents](../../index.md). For example, `chapter_preliminaries/ndarray.md` produces `chapter_preliminaries/ndarray.ipynb`. Counts include each chapter’s `index.md`, which becomes a readable overview with links to its section notebooks. The root book landing page and the drafts under `contrib/` are outside this inventory.

| Book order | Chapter or book section | Notebooks |
| --- | --- | ---: |
| Front matter | Preface | 1 |
| Front matter | Installation | 1 |
| Front matter | Notation | 1 |
| 1 | Introduction | 1 |
| 2 | Preliminaries | 8 |
| 3 | Linear Neural Networks for Regression | 8 |
| 4 | Linear Neural Networks for Classification | 8 |
| 5 | Multilayer Perceptrons | 8 |
| 6 | Builders’ Guide | 8 |
| 7 | Convolutional Neural Networks | 7 |
| 8 | Modern Convolutional Neural Networks | 9 |
| 9 | Recurrent Neural Networks | 8 |
| 10 | Modern Recurrent Neural Networks | 9 |
| 11 | Attention Mechanisms and Transformers | 10 |
| 12 | Optimization Algorithms | 12 |
| 13 | Computational Performance | 8 |
| 14 | Computer Vision | 15 |
| 15 | Natural Language Processing: Pretraining | 11 |
| 16 | Natural Language Processing: Applications | 8 |
| 17 | Reinforcement Learning | 4 |
| 18 | Gaussian Processes | 4 |
| 19 | Hyperparameter Optimization | 6 |
| 20 | Generative Adversarial Networks | 3 |
| 21 | Recommender Systems | 11 |
| Appendix | Mathematics for Deep Learning | 12 |
| Appendix | Tools for Deep Learning | 9 |
| Back matter | References | 1 |
| | **Total** | **191** |

## Implementation and verification

1. **Pilot three pages.** Convert the Preliminaries overview, its Data Manipulation section (`ndarray.md`), and Matrix Factorization (`mf.md`) from Recommender Systems. Together they exercise chapter navigation, framework selection, figures, and an MXNet-only example. Start with the repository’s [d2lbook and Colab configuration](../../config.ini). Verify the installation cell and imports in a fresh Colab runtime before applying that setup across the book.
2. **Generate one notebook per page in book order.** Keep the Markdown as the editable source. The proposed default is PyTorch for pages with multiple implementations. Include shared cells and the matching framework-specific explanations. For an example available only in MXNet, test its dependencies separately. If Colab cannot run the original implementation, port that example to PyTorch and check its results against the lesson.
3. **Make each notebook usable on its own.** Convert book cross-references and chapter contents to working links, resolve figures and citations, and render the References page from [the bibliography](../../d2l.bib). Point Colab launch links at the notebook path on the fork’s `master` branch. Supply dataset setup where a lesson needs it. Identify examples that require multiple GPUs, external services, or credentials in the affected notebook.
4. **Verify the full set.** Match every scoped Markdown path to exactly one sibling notebook, validate all 191 files with `nbformat`, and check links, figures, and code-cell order. Run executable notebooks from a clean runtime and record any hardware or service requirements alongside the results. For prose-only pages, check the rendered text, math, and navigation. Re-run generation and confirm the outputs are reproducible.
