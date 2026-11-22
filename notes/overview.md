# Wildlife Re-Identification Overview
 
## The challenge in plain words
 
We get a list of photos of hyenas and leopards. For each new photo, we must say which animal it is, or say that it is an animal nobody has seen before.
 
Think of it like face recognition, but for animals. Every hyena and leopard has its own pattern of spots, like a fingerprint. Researchers have a catalogue of animals they already know by name, such as HYE0042 or LEO0317. When a new photo comes in, we compare it against that catalogue and name the animal. If it matches nobody, we answer **new_individual**.
 
The twist: we never see the actual photos. We only get numbers that were computed from each photo, and we have to do all our matching using those numbers.
 
## What we are given
 
We get two groups of photos. The training set has 7,163 photos where we know which animal is in each one. The test set has 2,791 photos where we must work it out.
 
| What | Training photos (7,163) | Test photos (2,791) |
| --- | --- | --- |
| Species (hyena or leopard) | Yes | Yes |
| Viewpoint (which side of the animal faces the camera) | Yes | Yes |
| The animal's name (its identity) | Yes | **No, this is what we predict** |
| Summary numbers for the whole photo | Yes | Yes |
| Spot-pattern details | Yes | Yes |
 
For each photo, there are two kinds of numbers that stand in for the picture:
 
- **Summary numbers for the whole photo.** A list of 2,152 numbers that describes the photo overall. Two photos of the same animal usually have similar lists. This is our main tool for finding likely matches quickly.
- **Spot-pattern details.** Up to 500 small points on the animal's coat, each with its position and a short description of what that spot looks like. If many of these points line up between two photos, that is strong evidence they show the same animal.
A few things to keep in mind:
 
- Some animals have dozens of training photos, but many have only one or two.
- Some test photos show animals that are **not** in the training set at all. The correct answer for those is new_individual. The same new animal can appear in several test photos.
- A small number of photos have very few spot details, or a missing viewpoint.
## What we hand in
 
We submit one file with one row per test photo, 2,791 rows in total. Each row lists up to five guesses, best guess first.
 
```csv
id,predictions
te_00001,LEO0317 new_individual LEO0102
te_00002,new_individual
te_00003,HYE0042 HYE0007 HYE0198 HYE0011 new_individual
```
 
The rules for each row:
 
- Each guess is either a name from the training set or new_individual.
- Only guess animals of the same species as the photo. A leopard photo gets leopard names only.
- No name can appear twice in the same row.
- **Always use all five slots.** A wrong extra guess costs nothing, so leaving slots empty only throws away chances.
## How we are scored
 
The earlier the right answer appears in our list, the more points we get. The score is called MAP@5, and 1.0 is perfect.
 
| Where the right answer is | Points for that photo |
| --- | --- |
| 1st guess | 1 |
| 2nd guess | 1/2 |
| 3rd guess | 1/3 |
| 4th guess | 1/4 |
| 5th guess | 1/5 |
| Not in our five guesses | 0 |
 
Our final score is the average of these points across all test photos.
 
**Example with four photos:**
 
| Photo | Correct answer | Our guesses | Points |
| --- | --- | --- | --- |
| A | LEO0317 | LEO0317, LEO0102 | 1 |
| B | HYE0042 | HYE0007, HYE0042, new_individual | 1/2 |
| C | new_individual | LEO0102, LEO0009, new_individual | 1/3 |
| D | HYE0011 | new_individual, HYE0198 | 0 |
 
Average: (1 + 0.5 + 0.33 + 0) / 4 = **0.46**
 
What this means for us:
 
- Getting the right animal at the top of the list matters most.
- new_individual is just another possible answer. It should sit high in the list when we think the animal is unknown, and lower when we think we recognise it.
- The leaderboard we see during the contest uses only 30% of the test photos. The final ranking uses the other 70%, so a method that only does well on the visible 30% can drop at the end.
## Rules: what we can and cannot use
 
The course enforces these rules, and breaking them counts as academic misconduct. When in doubt, ask the TA first.
 
**We can use:**
 
- Only the numbers provided. We can combine, shrink or compare them however we like.
- Classic machine learning methods from the course, such as nearest-neighbour matching (find the most similar photos), linear and logistic regression, decision trees, random forests and gradient boosting.
- Simple neural networks trained from scratch, using scikit-learn only.
- Classic matching of the spot-pattern points between two photos, including checking that the matched points line up sensibly.
- These libraries: numpy, pandas, scipy, scikit-learn, statsmodels, imbalanced-learn, xgboost, lightgbm, catboost, networkx, opencv-python (only for matching the spot points we were given), faiss-cpu, matplotlib, seaborn.
- AI coding assistants to help write code and suggest ideas.
**We cannot use:**
 
- Any outside data, including searching for where these photos originally came from.
- Any pre-trained model, or computing new features from images.
- Deep-learning frameworks: PyTorch, TensorFlow, Keras or JAX.
- AutoML tools that build models automatically, such as auto-sklearn, TPOT or H2O AutoML.
- AI chatbots to produce the predictions or labels themselves.
- Labelling test photos by hand, or sharing code or predictions with other teams.
## Our end goals
 
We are not graded on leaderboard rank alone. By the end we need all of the following:
 
1. **A high leaderboard score.** Get the right animal, or new_individual, as close to the top of each list as possible.
2. **Three model versions, each better than the last.** Start with a simple first version, then show clear score improvements in version two and version three.
3. **An explanation of why each version improved.** Look at where the model makes mistakes, for example hyenas vs leopards, or known vs new animals, and use that to justify each change. We also need to say what the best model does well and where it still fails.
4. **A record of who did what.** Each person's work must show up in their own GitHub commits, plus a short summary in the final report.
5. **Everyone can explain everything.** Each of us must be able to explain all the models and analyses, including the parts a teammate built.
The course has not said how much each of these counts, so we should not ignore any of them.
 
## Key dates and admin
 
| What | When |
| --- | --- |
| Last day to submit on Kaggle | 27 Nov 2026 |
| Final presentation | 10 Dec 2026 |
 
Only our **last** Kaggle submission before the deadline counts, so the final one must be our best.
 
Things we must do throughout:
 
- [ ] Keep our notebook in the group representative's GitHub repository.
- [ ] Add our TA as a collaborator on that repository.
- [ ] Tag the notebook in Git for every Kaggle submission, with a unique version number and the date.
- [ ] Each person commits their own work under their own name.
The final notebook must contain only:
 
- Working code that produces the submission files for all three model versions.
- An explanation of how we improved over the first version.
- Short notes recording our results along the way.
## Words you will hear
 
| Term | Plain meaning |
| --- | --- |
| Re-identification | Recognising a specific individual animal again in a new photo. |
| Identity | The name of one specific animal, such as HYE0042. |
| new_individual | Our answer when the animal is not in the training catalogue. |
| Training set | Photos where we already know the animal's name. We learn from these. |
| Test set | Photos we must label. Kaggle scores us on these. |
| Global descriptor | The 2,152 summary numbers for a whole photo. |
| SIFT features | The spot-pattern details: up to 500 points per photo, each with a position and a description. |
| Viewpoint | Which side of the animal faces the camera, such as left or right. |
| MAP@5 | The score: points for having the right answer high in our top five guesses. |
| Public / private leaderboard | Scores on the visible 30% of test photos during the contest, and on the hidden 70% used for the final ranking. |
 