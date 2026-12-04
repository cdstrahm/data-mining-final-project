# Review Clustering: Findings from the Next Experiments

Dec 3, 2026 · Chimzi Chuku

Source: `NextExperiments.ipynb` (run 2026-12-02). Earlier results (reviewer types, bag-of-words text clusters) are in `InitialClusteringExperiment.ipynb`.

## Summary

Embedding the review text worked: it found real topics that bag-of-words missed, and those topics show that reviewer type strongly shapes what people write about. After our professor meeting we ran the four follow-ups from the intermediate report on the same 8,333 reviews, clustering every version with our own k-means.

| Question from our report | Short answer |
| --- | --- |
| Do sentence embeddings beat bag-of-words? | Yes. MPNet (all-mpnet-base-v2) found clearer topics and doubled the topic signal. |
| Does truncated SVD help? | Not much. Slightly higher silhouette, no clearer topics, less stable. |
| Do different reviewer types write about different things? | Yes, strongly (chi-square p ≈ 10⁻¹⁹⁶). |
| Does a rating mean something different depending on who wrote it? | Partly. Experienced reviewers rate less extremely on the same topic, but type barely shifts the average. |
| Does our k-means work correctly? | Yes. It matches scikit-learn's. Silhouette alone picks the wrong k, though. |

## What we tried

We turned each review into a list of numbers six different ways, then grouped them into 9 clusters with our own k-means (k = 9, the same as our report).

| Name | What it is |
| --- | --- |
| bow | Bag-of-words, our baseline: counts of each word. "Tasty" and "delicious" look unrelated. |
| svd100 | Bag-of-words squeezed into 100 themes of words that appear together (the SVD from our report). |
| wordllama | A small, fast model of word meanings, averaged over the review. |
| minilm | all-MiniLM-L6-v2, a small sentence model that reads whole sentences. |
| mpnet | all-mpnet-base-v2, a larger general-purpose sentence model. |
| bge | BAAI/bge-base-en-v1.5, a newer model built for search. |

We judged them on more than silhouette, because silhouette was near zero for all of them:

- **Topic signal (restaurant NMI):** how well the clusters line up with which restaurant a review is about, our stand-in for what was eaten. Higher means more about topic.
- **Mood signal (rating η²):** the share of star-rating differences the clusters explain. Higher means the clusters mostly sort happy from unhappy reviews.
- **Stability (ARI):** whether a fresh random start gives the same clusters. 1 means identical.
- **Readability:** the words and example reviews in each cluster, read by us.

**What is NMI?** Normalized mutual information measures how much knowing one grouping tells you about another, on a scale of 0 to 1. 0 means the clusters tell you nothing about the restaurant. 1 means each cluster maps exactly onto restaurants. We don't expect anywhere near 1, because one restaurant gets reviews about food, service and delivery, so we only compare it across methods. ARI is a similar 0-to-1 agreement score that we use to compare two clusterings.

## Finding 1: embeddings beat bag-of-words, and MPNet fits our question best

Sentence embeddings found clearer topics than bag-of-words, and MPNet had the most topic signal (0.19, about double bag-of-words' 0.09).

| Method | Topic signal (restaurant NMI) | Mood signal (rating η²) |
| --- | --- | --- |
| Bag-of-words | 0.092 | 0.11 |
| SVD | 0.094 | 0.11 |
| WordLlama | 0.167 | 0.33 |
| MiniLM | 0.181 | 0.38 |
| MPNet | **0.192** | 0.31 |
| BGE | 0.168 | 0.75 |
| MPNet, mood removed | 0.188 | 0.15 |

*8,333 reviews, k = 9.*

- **Embeddings understand meaning.** Bag-of-words scores "great food" vs "delicious meal" as 0.00 similar. The embedding models score it 0.65 to 0.79.
- **The newest model isn't the best here.** BGE's clusters mostly split happy from unhappy reviews (rating explains 75% of them), which is the weakness we wanted to avoid.
- **Removing mood from MPNet works.** Subtracting the happy-vs-unhappy direction halved the mood signal (0.31 to 0.15) and kept the topic signal (0.19). Its clusters read as clear topics: delivery problems, takeout food, biryani, desserts, nightlife, North Indian dishes, and service or staff.
- **SVD didn't help much.** It raised silhouette slightly but its clusters were no more topical than bag-of-words and changed the most between runs.

| Method | Silhouette | Stability (ARI) |
| --- | --- | --- |
| Bag-of-words | 0.017 | 0.72 |
| SVD | 0.037 | 0.52 |
| WordLlama | 0.019 | 0.75 |
| MiniLM | 0.028 | 0.74 |
| MPNet | 0.034 | 0.72 |
| BGE | 0.025 | 0.73 |

*Numbers come from the 2026-12-02 run. The clean re-run saved in `NextExperiments.ipynb` agrees within 0.01 for SVD and every embedding model. Bag-of-words moves more (silhouette 0.011, stability 0.60, mood 0.10), because its clusters change from run to run.*

Silhouette stays under 0.06 for every method, so reviews don't form sharply separated groups however we represent them. That's why we picked the model on topic signal and readability instead.

## Finding 2: different reviewer types write about different things

Reviewer type is strongly linked to topic (chi-square = 1,030, p ≈ 10⁻¹⁹⁶): about 75% of Minimal-text reviewers' reviews are delivery or takeout complaints, versus under 10% for Experienced reviewers.

Share of each reviewer type's reviews in each topic (rows sum to 100%):

| Reviewer type | Delivery problems | Takeout food | Biryani | Service & staff | Desserts | Dine-in & buffet | North Indian dishes | Nightlife | Praise & recommend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Minimal-text | 36.4% | 38.6% | 5.3% | 3.0% | 12.1% | 0.8% | 1.5% | 0.0% | 2.3% |
| Casual | 8.5% | 16.1% | 7.5% | 12.6% | 4.2% | 15.7% | 12.6% | 9.6% | 13.3% |
| Occasional | 4.4% | 12.0% | 5.4% | 10.3% | 5.9% | 22.0% | 13.7% | 14.4% | 12.0% |
| Active | 2.2% | 12.1% | 4.5% | 6.4% | 9.7% | 22.0% | 19.3% | 12.9% | 11.1% |
| Experienced | 0.8% | 8.5% | 3.6% | 3.4% | 8.2% | 24.5% | 30.3% | 10.0% | 10.7% |

*MPNet with mood removed, k = 9. Topic names are ours, from each cluster's words and example reviews.*

Experienced and Active reviewers spend most of their words on specific dishes and the dining experience (about 55% and 41% of their reviews). The lighter the reviewer, the more their reviews are about something going wrong with an order.

## Finding 3: experienced reviewers give more measured ratings, but not higher or lower ones

On the same topic, Experienced reviewers' averages span about 1.4 stars, while Casual reviewers' span about 2.6. That supports our report's claim that an experienced reviewer's rating is more measured.

| Reviewer type | Delivery problems | Takeout food | Biryani | Service & staff | Desserts | Dine-in & buffet | North Indian dishes | Nightlife | Praise & recommend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Minimal-text | 3.12 | 2.29 | 2.71 | 2.25 | 2.31 | 5.00 | 4.50 | – | 5.00 |
| Casual | 1.92 | 2.45 | 2.81 | 3.37 | 3.27 | 3.82 | 3.99 | 4.21 | 4.56 |
| Occasional | 2.34 | 2.82 | 3.18 | 2.88 | 3.67 | 3.59 | 3.80 | 3.97 | 4.26 |
| Active | 2.06 | 3.29 | 3.46 | 2.70 | 3.90 | 3.61 | 3.80 | 3.87 | 3.93 |
| Experienced | 2.80 | 3.61 | 3.58 | 3.05 | 4.00 | 3.87 | 4.04 | 3.97 | 4.16 |

*Mean star rating per cell, MPNet with mood removed, k = 9. Cells under about 1% of a type's reviews rest on very few reviews.*

- **Bad experiences:** Experienced reviewers are gentler. On delivery problems they average 2.80 stars against Casual reviewers' 1.92.
- **Good experiences:** they are more reserved. Praise reviews average 4.16 against 4.56.
- **The average barely moves.** Once we know a review's topic, adding reviewer type improves our prediction of its star rating by almost nothing (ΔR² ≈ 0.003). Reviewer type alone explains under 2% of rating differences. So type shapes how extreme a rating is, not whether it's higher or lower overall.

Caution: Experienced reviewers wrote very few delivery reviews (under 1% of theirs), so that one number rests on a handful of reviews. We should add review counts to each cell before quoting it.

## Finding 4: our k-means is correct, but silhouette picks the wrong k

Our k-means gives the same result as scikit-learn's (identical cost of 1.037, agreement ARI = 0.99), so the code is right. On fake reviewers with 5 known groups, though, silhouette picked k = 2 every time.

We generated 7,442 fake reviewers from a mixture of 5 bell-shaped groups fitted to our real reviewer features, then checked how well k-means at k = 5 put them back in their true groups.

| Fake data | Best k by silhouette (truth = 5) | Our k-means (ARI) | Best possible (ARI) |
| --- | --- | --- | --- |
| Round groups, the shape k-means expects | 2 | 0.67 | 0.89 |
| Stretched groups, closer to real data | 2 | 0.19 | 0.98 |

- **Silhouette isn't a reliable way to pick k** for reviewer data. Our report's choice of k = 5 for interpretability was the right call, and we should say so.
- **k-means struggles with stretched groups.** The reviewer types are a useful way to split reviewers, not proof of 5 naturally separate groups. That belongs in our limitations.

## Limitations and questions for the team

The results hold up, but a few gaps need a decision before the final report.

- **Topic signal is a stand-in.** Restaurant NMI measures cuisine more than aspects like service or price, so we also relied on reading the clusters ourselves.
- **Topic names are ours.** We named each cluster from its top words and example reviews. A teammate should check them.
- **Some cells are small.** Rare combinations, like Experienced reviewers' delivery reviews, need review counts shown next to the averages.
- **Pretrained models.** MPNet was trained by someone else. We should confirm with the professor that this is fine for the course, since our clustering is still our own code.

Questions to settle together:

1. Do we adopt MPNet with mood removed as our main text representation?
2. Do we keep k = 9 for text, or try a few values of k on the MPNet clusters?
3. Should the final report frame reviewer type as shaping how extreme ratings are, rather than how high they are?
4. Who adds review counts to the rating table and re-checks the topic names?
