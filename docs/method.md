# How Artemis works

This page explains the final model (v3): the problem, what the data looks like, how we measured progress, and each step of the pipeline. For how we got here, see [experiments.md](experiments.md).

## The problem

Each query is a photo of a spotted hyena or a leopard. We return five guesses, best first. A guess is either an animal from the catalogue (`HYE0042`, `LEO0317` …) or `new_individual`, meaning the animal is not in the catalogue. Only animals of the photo's own species may be guessed.

| | Photos | Animals | Labels |
|---|---:|---:|---|
| Catalogue (train) | 7,163 | 550 (205 hyenas, 345 leopards) | known |
| Queries (test) | 2,791 | unknown | what we predict |

A probe submission (all `new_individual`) showed that about **31% of test photos are new animals**. A second probe split this into about 40% for hyenas and 24% for leopards. This is an *open-set* problem: the model must recognise known animals and also notice when an animal is unknown.

**Scoring:** MAP@5. Each query earns 1/rank if the right answer is in the top five, and 0 otherwise. The final score is the mean over queries.

## What the data looks like

Photos come only as precomputed numbers:

- **Global descriptor:** 2,152 numbers per photo. Rows are not unit length, so we normalise them and compare with cosine similarity.
- **SIFT keypoints:** up to 500 per photo, each an (x, y) position and a 128-number description. Hyena photos have far fewer keypoints than leopard photos.

Four findings shaped everything else:

1. **The species mix shifts.** Hyenas are 26.7% of train but 43.6% of test, so validation scores are weighted to the test mix.
2. **Many animals have few photos.** 99 of 345 leopards have just one; the median leopard has three. One photo seldom shows the same side as the query.
3. **Left and right flanks differ.** They show different parts of the coat, so a catalogue with only the other flank gives little to match.
4. **Train has bursts of near-identical photos; test does not.** 15.3% of train photos have a near-twin in train (cosine above 0.9), against 1.0% of test photos. Test photos come from different occasions than the catalogue. A random hold-out of train photos is therefore far too easy.

<img alt="Best-match similarity for known train photos, the same photos acting as new animals, and test photos" src="figures/best_match_similarity.png">

*How close each photo's best catalogue match is. Blue: known animals in train. Orange: the same photos with their own animal hidden, acting as new animals. Green: test photos, which sit between the two.*

## How we validate: the thinned ruler

Kaggle's public score uses only 30% of the test set and allows few submissions a day, so we needed a local score we could trust.

1. **Hide whole animals.** Each split removes 31% of animals per species from the catalogue. Their photos become "new" queries.
2. **Separate learning from scoring.** Animals are split into two fixed halves, A and B. Models learn from splits of one half and are scored on splits of the other, then the halves swap.
3. **Thin near-duplicate groups.** Photos are grouped by cosine ≥ 0.72, and at most three queries per group are scored, so bursts of near-identical frames don't inflate the score.
4. **Weight by species** using the test set's mix.

Early, simpler rulers were about 0.05 above the public leaderboard. For the final versions, the thinned ruler is within 0.000–0.005 of Kaggle. Run-to-run noise is about ±0.002, so we treat smaller gains with suspicion.

## The final model, step by step

Everything runs per species, using only numpy, scipy, scikit-learn and LightGBM.

### 1. Score every catalogue photo

For a query *q* and a catalogue photo *p*:

```
score(q, p) = 0.5 × cosine(q, p) + 0.5 × cosine_LDA(q, p) + 0.08 × log(1 + inliers(q, p))
```

- **cosine:** similarity of the normalised global descriptors.
- **cosine_LDA:** the same after projecting the descriptors with PCA (2,152 → 512) and then LDA (512 → 128). PCA keeps the largest variation. LDA uses the animal labels to keep the directions that separate individuals. LDA alone ranks worse than raw cosine, but averaging the two beats both.
- **inliers:** the number of SIFT keypoints that match between the two photos *and* agree on one geometric transform (RANSAC). Matches need a Lowe ratio below 0.8 and must fit within 8 px. Every query is matched against every same-species photo, about an hour on 64 cores, cached once. The log makes the step from 0 to 10 spots count far more than 50 to 60.

An animal's score is its best photo's score. Three more sources add evidence:

- **MLP:** a one-hidden-layer network (PCA 256 → 1,024 units) trained from scratch on the catalogue. It gives each animal a probability. Unlike nearest-neighbour matching, it learns from all of an animal's photos.
- **Linked queries:** test photos of the same species that share ≥ 10 spots or cosine ≥ 0.70 probably show the same animal, so they share evidence.
- **Pseudo-catalogue:** a query whose top animal has ≥ 10 matched spots joins the catalogue as an extra photo of that animal. Other queries are re-scored against it.

### 2. Shortlist and re-rank

The 20 best animals become candidates. For 94% of known queries the right animal is somewhere in these 20. Often, though, it isn't first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/shortlist_dark.png">
  <img alt="Rank of the right animal before re-ranking: 81.0% first, 6.7% 2nd–4th, 3.5% 5th–10th, 2.4% 11th–20th, 6.4% outside the top 20" src="figures/shortlist_light.png">
</picture>

Each candidate is described by 29 clues:

- its score, rank and gap to the leader;
- best raw and LDA cosine, and the mean of its three best photo scores;
- best and second-best spot counts, and how many of its photos share ≥ 4 or ≥ 8 spots;
- pseudo-catalogue score, MLP probability, linked-query evidence and PLDA score;
- photo count and same-flank photo count;
- **reverse-neighbour signals:** is this animal a "hub" that resembles everything (CSLS)? Does the animal's photo also pick this query as a close neighbour?
- **spot distinctiveness:** spot matches count for more when that photo rarely matches other animals;
- **whitened similarity:** cosine after within-class whitening. This turns down the directions in which photos of the *same* animal vary (pose, light), with 50% shrinkage for stability.

A **LightGBM LambdaRank** model learns from these to re-order the 20 candidates. It learns from pairs of candidates within the same query, and gives more weight to swaps that change the top of the list (measured by NDCG). A smaller pairwise model, trained on "right animal versus strongest rival" pairs, is blended in. A hand-weighted formula can't weigh "many matched spots, weak cosine" against "strong cosine, no spots". The re-ranker learns that trade-off, and it was the largest single gain in the project.

### 3. Place `new_individual`

A separate gradient-boosted classifier estimates the probabilities that the answer is the 1st, 2nd, 3rd or 4th candidate, `new_individual`, or someone else. Its inputs are similarity gaps, spot counts, PLDA scores, flank coverage, test-photo clusters and other "how confident are we" signals. `new_individual` is inserted at the position with the highest **expected MAP@5**: first when the model thinks the animal is new, lower when it only might be. The final probabilities blend two such models (80/20).

To avoid fooling itself, the placement model is trained on lists re-ranked by a ranker that never saw those splits (cross-fitting). At test time it therefore sees lists like the ones it learned from.

### 4. Second pass

Queries whose top answer has probability ≥ 0.8 of being right (about half of them, 95% of which are correct on validation) join the catalogue. Steps 1–3 then run again with the larger catalogue.

## Where it works and where it fails

Local thinned-ruler results for the final model:

| Group | MAP@5 |
|---|---:|
| All queries | 0.876 |
| New animals (`new_individual` first for 91.5%) | 0.957 |
| Known animals (right animal first for 85.5%) | 0.839 |
| Known, with ≥ 10 matched spots to the right animal | 0.987 |
| Known, animal has only 1–2 catalogue photos | 0.427 |
| Known, no catalogue photo of the same flank | 0.371 |

The model is strong when spot evidence exists and weak when it doesn't. For 6.4% of known queries the right animal is outside the top 20. None of those share 8 or more spots with it, only 35% have a same-flank catalogue photo, and 54% belong to animals with one or two photos. That is a limit of the available features rather than of the ranking. The remaining fixable error is the new-versus-known decision on borderline photos: perfect placement would reach about 0.915.
