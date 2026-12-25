<p align="center"><img src="docs/banner.svg" width="100%" alt="What are they talking about? Lip reading from video"></p>

# What are they talking about? Lip reading from video

[![tests](https://github.com/mmd607/lip-reading/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/lip-reading/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-2f7a54)

[How it works](#how-it-works) · [Run it](#run-it) · [Results on GRID](#results-on-grid) · [What these numbers do not say](#what-these-numbers-do-not-say)

Give the panel a video of someone speaking English. It finds the face, also a small one at the far end of a hall, reads
the lips **without using the sound**, and says which topic the words point to. It can learn from your own videos, and it
says "not recognisable" when the picture does not contain the answer.

![demo](docs/demo.gif)

*The first six test clips of a speaker the model never saw, mistakes included. Red words are wrong.*

![distance](docs/distance.png)

## How it works

| step | file | what happens |
|---|---|---|
| find | `face.py` | searches the frame in ever smaller tiles, then follows a magnified window around the face |
| measure | `face.py` | lip opening, mouth width, chin drop, head turn, and the mouth's width in real pixels |
| check | `pipeline.py` | under 12 px, or with the face mostly hidden, it refuses instead of guessing |
| read | `model.py`, `decode.py` | 3D convolutions, ResNet-18, Conformer, Transformer decoder; joint CTC and attention beam search |
| topic | `topics.py` | text model that starts from seed words and moves towards your own labelled videos; may answer "unclear" |
| learn | `adapt.py` | the sound track is transcribed locally and teaches the upper layers; whole videos are held back as a check |

The network is a compact rewrite of the [Auto-AVSR](https://github.com/mpc001/auto_avsr) video model (250 M parameters)
that loads the published weights. The authors report 20.3% word error on LRS3 (TED talks); that test set is not included
here, so this repository does not repeat the number. Tokenizer, weight reader, beam search and CTC scoring are written
from scratch.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_weights.py   # about 1 GB, checksums verified
streamlit run app.py                 # Persian and English interface, this computer only
```

A 6 GB GPU is enough. Learning also downloads a Whisper model (`small.en`) the first time.

## Results on GRID

[GRID](https://zenodo.org/records/3625687) has people saying odd commands such as "bin blue at f two now". Speakers s2 and
s3 were used for learning, s4 for every choice, and s5 only for the numbers below.

**Learning works across people.** 300 clips of 3 seconds (15 minutes of video) from two speakers, then a test on
100 clips of a third person:

| speaker never seen before | words wrong | 95% interval | sentences fully right |
|---|---|---|---|
| general model | 56.5% | 51.5 – 61.2% | 1 of 100 |
| after learning | 13.5% | 10.0 – 16.8% | 52 of 100 |
| after learning, clips also shown from far away | **7.7%** | 4.8 – 10.5% | 70 of 100 |

**Distance.** The same 50 clips were shrunk into a 720p frame, given sensor noise, compressed as H.264, and sent through
the whole system, face search included:

| mouth width | 41 px | 24 px | 18 px | 14 px | 11 px | 8 px |
|---|---|---|---|---|---|---|
| general model | 55% | 71% | 79% | 81% | 86% | 95% |
| after learning | 11% | 24% | 33% | 42% | 42% | 46% |
| after learning, also from far away | **7%** | **17%** | **24%** | **26%** | **29%** | **35%** |

"From far away" means that each training clip is also used in two shrunken, noisy, compressed versions. The panel learns
this way by default. That version trained for 7 rounds and the plain one for 5, but the plain one had stopped improving
after round 4. Each version was trained once.

The face was found in every clip, even with an 8 px mouth. Finding a face is far easier than reading it.

## What these numbers do not say

- GRID uses 51 words in a fixed order. Part of the gain from learning is that the model picks up this pattern, so do not
  expect 7.7% on free speech.
- **Topic accuracy has not been measured on real videos.** GRID sentences have no topic. The topic model is only covered
  by unit tests on written text.
- One test speaker, frontal view, good light, and a simulated distance. A real hall adds head turns, blur and shadows.
- p, b and m look identical on the lips. "Pin blue" for "bin blue" is a typical error, and context is the only cure.
- For a mouth 24 px wide the whole face must be roughly 65 px wide. Zoom lenses or 4K help more than any software.

## Reproduce

```bash
# put s2.zip ... s5.zip of GRID into data/grid/clips/<speaker>/*.mpg, then
python scripts/prepare_grid.py
python scripts/evaluate.py tune && python scripts/evaluate.py adapt && python scripts/evaluate.py adapt_far
python scripts/evaluate.py distance && python scripts/evaluate.py distance --adapted
python scripts/evaluate.py distance --adapted-far
python scripts/plot.py
pytest -q
```

## Use it responsibly

Reading lips from a distance can expose private conversations. Use it only on people who agreed to be recorded and
analysed. It does not identify anyone, and nothing leaves the computer.

## Licences

Code: MIT. `assets/` (vocabulary and reference face) comes from Auto-AVSR, Apache-2.0. The pretrained weights are
downloaded, not redistributed; their authors note that they may carry terms from their training data, so check before any
commercial use. GRID: Cooke, Barker, Cunningham and Shao (2006), CC BY 4.0.
