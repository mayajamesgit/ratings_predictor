# Report section: Divine

My parts of the project were the season table, the example filters, M2 and the continuation classifier. Below I go through what I did for each one, the problems I ran into, and how I thought about them.

## 1. Season table

The first thing we needed was one rating per season. IMDb only gives ratings per episode, so I had to join the episodes to their ratings and then average them for each season.

Steps:
1. Join each episode (`title.episode`) to its rating and vote count (`title.ratings`).
2. Drop episodes with fewer than **20 votes**. An episode with only 3 votes can have a really random rating, so I didn't want those pulling the season average around.
3. Average the remaining episodes to get one rating per season (`mean_rating`). I also kept a vote-weighted average and the median in case we wanted to compare later.
4. Count the episodes in each season. I counted every episode, even ones with no rating, because the episode count is supposed to be something you know before the season airs. It shouldn't depend on how many people voted later.
5. Keep only shows with at least 3 seasons, since the smallest example we can make is "seasons 1 and 2 → predict season 3".

The IMDb data was messier than I expected, so I had to make some choices:
- **Episodes with no season number** (about 2.1 million of them) were dropped, because there's no way to tell which season they belong to.
- **Season 0** is usually specials or pilots, so I dropped it. It turned out IMDb doesn't really use season 0 though; specials just don't get a season number at all.
- **Talk shows numbered by year** (like "season 2019") aren't real seasons, so I dropped those shows (37 of them).
- **A season needs at least 2 rated episodes.** One episode isn't enough to stand for a whole season.
- **Gaps.** Sometimes after filtering a show would have seasons 1, 2 and 4, with season 3 missing. The models need an unbroken run of seasons, so I cut the show at the first gap and kept only seasons 1 and 2. A show that didn't start at season 1 got dropped.

With the group's shared IMDb download, the final table has **3,541 shows and 19,068 seasons**.

## 2. Example filters

After looking at the season table, two things seemed off to me:
- Some "seasons" had over 50 episodes. These are daily shows and soaps, which work pretty differently from a normal TV series.
- Some seasons started in 2026 and might still be airing, which means their rating is based on only part of the season.

At first I thought about removing these from the season table itself. But by then the shared split had already been made from the season table, so changing it would mean everyone redoing their work. Instead I wrote `filter_examples`, which removes these cases after the examples are built, so the season table stays the same for everyone.

The two rules:
- Drop any show that has a season with more than 50 episodes: **128 shows, 714 examples**.
- Drop examples where the season we're predicting started in 2026: **340 examples**.

That took us from 11,986 examples to **10,932**. M0's test error went from 0.280 to 0.268, which makes sense since the removed cases were the messier ones.

## 3. M2: ratings + content

M2 asks: if we know things about the next season before it airs, does that help predict its rating?

What M2 uses:
- **Past ratings**: the same six rating features as M1 (last rating, average, trend, change from the season before, lowest, highest), using Kuro's shared function so M1 and M2 start from exactly the same numbers.
- **Content about the next season**: how many episodes it has, how long the gap was since the last season, how many of the directors and writers changed, and the show's genres.
- **The plot summary**: I turned each show's TVmaze summary into 20 numbers using TF-IDF and SVD. TF-IDF scores which words are important in each summary, and SVD squishes those scores down into a small number of "themes". I only let it learn from the training shows, so the test shows can't sneak in.

I tried ridge regression and gradient boosting. One thing that helped was predicting the *change* from last season instead of the rating directly, since next season is usually pretty close to the last one.

Results on the test set (average error in IMDb rating points, from the group's final run):

| Model | Error |
|---|---|
| M0 (repeat last season) | 0.2684 |
| M1 (Kuro's, ratings only) | 0.2586 |
| M2 without plot summary | 0.2582 |
| M2 with plot summary | 0.2581 |

The main finding was that **content barely helps** once you already know the past ratings. M2 is about the same as M1: Modupe's paired bootstrap gives a 95% interval of [−0.0029, +0.0019] for the difference, which includes 0, so the tiny improvement could just be noise. At first I thought something was broken, so I checked that every example actually got its content features (they did, and 92% had a plot summary). Then I checked how much each content feature relates to the change in rating, and they all barely do. The strongest one was the gap since the last season (correlation −0.06), and even that was tiny. Ridge also picked the strongest setting for shrinking the extra features, which points the same way.

So this ended up being the "null result" we mentioned in the proposal: past ratings already tell you most of what you can know.

## 4. Continuation classifier

The question here is: after season N, does the show get another season? Each example is a show after one of its seasons, and the answer is yes (continued) or no (ended).

### The latest-season problem

The tricky part was the label. For a show that's still running, we don't know yet if it'll get another season after its latest one. The plan was to use TVmaze's status (Ended, Running, To Be Determined) and drop the latest season for shows that aren't marked Ended.

My first worry was: if I drop the latest season of a "To Be Determined" show, doesn't the season before it have the same problem? Wouldn't I just keep dropping seasons forever? But then I worked through an example. Say a TBD show has 4 seasons:

| After season | Did another season come? |
|---|---|
| 1 | Yes, season 2 exists |
| 2 | Yes, season 3 exists |
| 3 | Yes, season 4 exists |
| 4 | Don't know yet → drop |

Only the very last season is unknown. Season 3's answer was never in question, because season 4 actually came out. So dropping the last season doesn't push the problem back to the one before it. The same goes for shows that aren't on TVmaze at all.

There's one side effect: shows that are still running can only give "yes" examples, never "no". That's a small bias, but it's the honest way to handle it, since we really don't know their answer.

### The low-vote problem

The second issue came from my own season table. Because I cut shows at gaps and dropped seasons with too few votes, the season table doesn't always end at a show's real last season. For example, if a show really ran 8 seasons but season 6 had very few votes, our table stops at season 5. If I used the table, it would say the show ended after season 5, which isn't true.

My first thought was to bring the low-vote seasons back. But that would put the noisy ratings I'd removed back into the data, and those seasons don't have enough votes to be a reliable input.

What I realized is that the label and the inputs don't have to come from the same place. To answer "did season 6 happen?", I can just check IMDb's full episode list. I don't need season 6's rating for that. So:
- The **inputs** still only use the clean ratings from the season table (seasons 1 to 5 in the example).
- The **label** for "after season 5" checks IMDb, sees season 6 exists, and says **yes**.
- No examples are made past where the table stops, since there's no reliable rating to use.

This fixed **665 labels**. 213 of those were ended shows that would have been wrongly labelled as "ended" too early. The other 452 were running or unknown shows that would have been thrown out, but are actually known "continued" examples.

### Models and results

Only about 16% of examples are "ended", so a model could get 84% accuracy by always saying "continued". To stop that, I used `class_weight="balanced"`, which makes the model pay more attention to the rare "ended" examples. I also left out the long-season shows, same as the filters.

I scored the models with AUC and F1:
- **AUC**: if you pick one show that continued and one that ended, how often does the model give the continued one a higher chance? 0.5 is a coin flip, 1 is perfect.
- **F1 for "ended"**: how well the model catches shows that end, balancing the ones it misses against false alarms.

Test results:

| Inputs | Model | AUC | F1 (ended) |
|---|---|---|---|
| Ratings | Logistic regression | 0.665 | 0.324 |
| Ratings | Gradient boosting | 0.779 | 0.374 |
| Ratings + genres | Gradient boosting | 0.816 | 0.430 |
| Ratings + genres + votes | Gradient boosting | **0.822** | **0.440** |

Gradient boosting did much better than logistic regression, which tells me the patterns aren't simple straight lines. Genres helped a lot, and votes helped a bit more. Catching shows that end is still hard, though. A lot of shows end even with good ratings, for reasons that aren't in our data, like budget or the story just being finished.

### Fixing the chances

When I built the demo, I noticed the "chance of another season" was really low for most shows, even ones that obviously kept going. My first thought was that the model hadn't learned much. But when I compared what it said to what actually happened, the pattern was clear: when it said about 30%, around 69% of those shows actually continued. It was ranking shows well (that's what the AUC measures), but the percentages themselves were too low.

The cause was `class_weight="balanced"`. It stopped the model from always saying "continued", but it also made the model act like half of all shows end. To fix the numbers without changing the model, I added isotonic regression, which learns "when the model says X, the real rate is Y". I fit it on out-of-fold predictions from the training shows only, so the test set isn't used. After that, the average chance on the test set is 85%, against a real rate of 86%, and the Brier score (how far off the chances are, lower is better) went from 0.172 to 0.103. The AUC stayed at 0.82.

## 5. Limitations

- IMDb ratings and votes are what they are today, not what they were when each season aired. Shows that kept going may have picked up more votes on older seasons later, which could make the classifier look a bit better than it really is.
- Genres and plot summaries are also current versions, so they might reflect later seasons.
- Running shows can only give "continued" examples in the classifier.
- For the classifier's episode list I used an IMDb download from Nov 18, while the shared season table is from Nov 22. They're only four days apart, so this shouldn't change much.

## 6. What I'd do differently

- Decide on the long-season and still-airing rules before making the shared split. That way they could have gone into the season table directly, instead of needing a separate filter step.
- Keep track of each show's real last season in the season table from the start, since the classifier ended up needing it anyway.
