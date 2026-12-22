# Too Good To Be True

Ten machine learning models with impressive scores. Each one hides a mistake that makes its score worthless. Can you find the line?

![A model diagnoses Parkinson's disease from voices with 93.9% accuracy. The player suspects the model line and is told it is fine, then picks the line that makes the folds. A red ring appears, 93.9% is crossed out and 72.4% is written below.](docs/puzzle.gif)

**[Play it in your browser](https://codervedu.github.io/To-good-to-be-true/)**, or run it on your own machine:

```bash
python -m http.server 8000 -d docs    # then open http://localhost:8000
```

Or open a notebook in [`cases/`](cases), where you can change the code and run it.

## The ten puzzles

| | Puzzle | The claim | Data |
|---|---|---|---|
| 1 | [The hotel that always knew](cases/01-hotel/puzzle.ipynb) | 99.9% of cancellations predicted | Real: two hotels in Portugal |
| 2 | [The alarm that hardly ever rang](cases/02-smog/puzzle.ipynb) | 97.9% of days judged correctly | Real: fine dust in four German cities |
| 3 | [The doctor who knew every voice](cases/03-voices/puzzle.ipynb) | 93.9% of recordings diagnosed | Real: 195 voice recordings |
| 4 | [The forecast that never missed](cases/04-air/puzzle.ipynb) | R² of 1.00 | Real: a busy road in Frankfurt |
| 5 | [The patients who were copied](cases/05-patients/puzzle.ipynb) | 100% of severe cases found | Real: 442 diabetes patients |
| 6 | [The currency prophet](cases/06-euro/puzzle.ipynb) | R² of 0.989 over ten years | Real: European Central Bank rates |
| 7 | [The thirty magic genes](cases/07-genes/puzzle.ipynb) | 96.7% of patients diagnosed | Random numbers, on purpose |
| 8 | [The postcode that told on you](cases/08-parcels/puzzle.ipynb) | 95.4% of late parcels predicted | Coin flips, on purpose |
| 9 | [The lucky seed](cases/09-seed/puzzle.ipynb) | 81% of days called correctly | Real: European Central Bank rates |
| 10 | [The reader who watched the scanner](cases/10-scanners/puzzle.ipynb) | 100% of digits read correctly | Real digits, made-up scanners |

These mistakes are not just for beginners. Researchers at Princeton list [41 papers that found such errors, affecting 648 published studies in 30 fields](https://reproducible.cs.princeton.edu/).

<details>
<summary>Spoiler: what is left of each score</summary>

| | The claim | The honest result | The mistake |
|---|---|---|---|
| 1 | 99.9% | 77.1% | A column that is only filled in after the answer is known |
| 2 | 97.9% | 9 of 64 smog days caught | Accuracy, where nearly every day is clean |
| 3 | 93.9% | 72.4%, and always saying "ill" gives 75.4% | The same person in training and test |
| 4 | R² 1.00 | R² 0.81, and "same as now" gives 0.79 | An average that looks one hour ahead |
| 5 | 100% | 3 of 11 severe cases found | Rows copied before the split |
| 6 | R² 0.989 | 0.1% worse than repeating yesterday's rate | No comparison with a simple rule |
| 7 | 96.7% | 46.7% | Columns chosen by looking at the test rows |
| 8 | 95.4% | 50.5% | Averages of the answer that include the row's own |
| 9 | 81% | 54%, and "always down" gives 60% | 500 tries, and the test month picked the winner |
| 10 | 100% | 0% when the offices swap digits | A shortcut that the test set shares |

Six puzzles depend on a random split or random data, so we ran those 20 times with different seeds (`python -m toogood.repeats`):

| Puzzle | Broken, average (range) | Repaired, average (range) |
|---|---|---|
| 1 Hotel | 99.9% (99.9 to 99.9) | 76.9% (76.5 to 77.1) |
| 3 Voices | 94.1% (92.8 to 96.4) | 74.7% (72.4 to 79.6) |
| 5 Patients | 100.0% (99.0 to 100) | 36.8% (18.2 to 63.6) |
| 7 Genes | 97.9% (93.3 to 100) | 46.2% (21.7 to 66.7) |
| 8 Parcels | 95.3% (94.7 to 95.8) | 50.1% (48.9 to 51.0) |
| 10 Scanners | 100% (100 to 100) | 99.4% (98.9 to 99.9) |

The false scores hold every time. The honest ones for puzzles 5 and 7 swing widely, because they rest on 11 severe cases and 60 people.

</details>

## Check your own data

The same faults can be hunted in any train/test split:

```bash
pip install git+https://github.com/Codervedu/To-good-to-be-true
toogood train.csv test.csv --target cancelled --group guest_id --time arrival
```

```
FAULT    Copied rows: 39.5% of test rows also appear in training, with identical features. ...
FAULT    Giveaway columns: One column alone nearly predicts the answer: days_since_update (1.00), ...
```

It looks at the data, not at your code. It returns exit code 1 when it finds a fault, so it can guard a pipeline. In Python, use `toogood.check(train, test, target="cancelled")`.

| Check | Question |
|---|---|
| Copied rows | Is a test row also in training? |
| Shared groups | Is the same person or machine on both sides? |
| Time order | Does training reach into the test period? |
| Giveaway columns | Does one column nearly give the answer? |
| Hidden sum | Do several columns add up to the answer? |
| Lopsided answer | Is "always no" already accurate? |
| Repeats itself | Is "same as last time" already a great forecast? |

**It catches 8 of the 10 puzzles.** It misses 7 and 9. Their data looks perfectly clean, because the mistake happened in what someone did before or after the split. No data check can see that. Run `python -m toogood.coverage` for the details.

**It also raises questions about sound data.** On the repaired puzzles it still reports identical bookings in 1, and warns about good but honest columns in 2 and 10. Treat a finding as a reason to look, not as a verdict.

## How it works

Each puzzle is a folder with four short files:

| File | What it holds |
|---|---|
| `broken.py` | The model with the mistake. It ends by setting `score` |
| `clue.py` | A small table that gives it away, called `clue` |
| `fixed.py` | The repaired version, with its own `score` |
| `case.toml` | The story, the guilty line, and replies to wrong guesses |

`python -m toogood.build` runs them all, then writes the notebooks and the data for the page. Nobody types a score by hand: the texts have gaps such as `{broken[score]:.1%}`, and the tests check that the page still matches the code.

```bash
pip install -r requirements.txt
python -m toogood.build    # under a minute
python -m pytest
```

## Add your own puzzle

Have you been fooled by a score? Copy a folder in `cases/`, change the four files, run the build and open a pull request. A good puzzle has one mistake, fewer than 30 lines, and a story that fits in three sentences.

## Try this next

Each puzzle ends with its own exercise. Three bigger ones:

1. **Catch puzzle 9.** The checker cannot know how often you peeked at the test set. Write a small wrapper that counts, and warns you.
2. **Hide a mistake better.** Change puzzle 1 so that the checker misses it, then improve the checker.
3. **Test an old project of yours.** Run the checker on its split. Many people find something.

## Limits

- The models are small and simple on purpose. The aim is to make each mistake visible, not to build the best model.
- Puzzles 7 and 8 use random numbers, and the scanners in puzzle 10 are made up. There, we know the true answer.
- The hotel file has many identical bookings. We left them in, so even the repaired score is somewhat generous. The exercise for that puzzle deals with it.
- The voice data has 32 people, 8 of them healthy. It says little about diagnosing Parkinson's disease.
- The checker uses fixed thresholds that we chose by judgement. It can miss faults and question honest data.

## Similar work

[LeakageDetector](https://arxiv.org/abs/2503.14723) and the [static analysis](https://arxiv.org/abs/2209.03345) by Yang and colleagues find leakage by reading your code. This project teaches you to spot it, and its checker reads the data instead.

## Credit

- Hotels: Antonio, de Almeida and Nunes, [Hotel booking demand datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060) (2019), CC BY 4.0. We kept eight columns.
- Air: German Environment Agency (UBA) and the state measuring networks, via the [OpenAQ archive](https://registry.opendata.aws/openaq/). Live readings, averaged by us.
- Voices: Little and colleagues (2007), [Parkinsons dataset](https://archive.ics.uci.edu/dataset/174/parkinsons), UCI Machine Learning Repository, CC BY 4.0.
- Euro rates: [European Central Bank](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html) reference rates, a selection of the published table.
- Diabetes patients (Efron and colleagues, 2004) and digits (Alpaydin and Kaynak, UCI) come with scikit-learn.
- Typefaces: Andika, Playwrite DE Grund and Spline Sans Mono, [SIL Open Font License](docs/fonts/OFL.txt).

Code: [MIT](LICENSE).
