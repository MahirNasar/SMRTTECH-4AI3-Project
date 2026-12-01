"""Build the CNN vs KNN guide (PDF) for first-year engineering students.
   python docs/report/make_figures.py          (nbacnn env: figures from committed results)
   <python with reportlab> docs/report/build_report.py   (run from cnn/)
Every number in the text comes from the committed results in cnn/results/."""
import sys
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether,
                                ListFlowable, ListItem, PageBreak, CondPageBreak)

FONT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/opt/homebrew/Caskroom/miniforge/base/envs/nbacnn/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")
for name, file in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
                   ("DV-BI", "DejaVuSans-BoldOblique.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")

OUT = Path("docs/report/CNN_vs_KNN_explained.pdf")
FIG = Path("docs/report/figures")
INK, INK2, BLUE, ORANGE, RULE, TINT, TINT2 = (colors.HexColor(h) for h in
    ("#191919", "#555555", "#257de0", "#f47230", "#d9d9d9", "#eef4fd", "#fff3ec"))
W = letter[0] - 1.7 * inch

body = ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.4, leading=11.2, textColor=INK2, spaceAfter=4)
cap = ParagraphStyle("cap", parent=small, fontName="DV-I", spaceBefore=2, spaceAfter=10)
h1 = ParagraphStyle("h1", parent=body, fontName="DV-B", fontSize=15, leading=19, spaceBefore=10, spaceAfter=6, textColor=INK)
h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4, textColor=INK)
title = ParagraphStyle("title", parent=body, fontName="DV-B", fontSize=22, leading=27, spaceAfter=6)
sub = ParagraphStyle("sub", parent=body, fontSize=11.5, leading=15, textColor=INK2, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11.2, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")
box_s = ParagraphStyle("box", parent=body, fontSize=9.2, leading=13, spaceAfter=3)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
H1 = lambda t: story.extend([CondPageBreak(1.6 * inch), Paragraph(t, h1)])
H2 = lambda t: story.extend([CondPageBreak(1.1 * inch), Paragraph(t, h2)])

def bullets(items, style=body):
    story.append(ListFlowable([ListItem(Paragraph(i, style), leftIndent=12, value="•") for i in items],
                              bulletType="bullet", start="•", leftIndent=12, bulletFontName="DV", spaceAfter=4))

def callout(label, text, tint=TINT, edge=BLUE):
    t = Table([[Paragraph(f"<b>{label}</b><br/>{text}", box_s)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), tint), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.extend([t, Spacer(1, 8)])

def table(rows, widths, header=True, bold_rows=()):
    data = [[Paragraph(str(c), cellb if (header and r == 0) or r in bold_rows else cell) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2), ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), TINT))
    t.setStyle(TableStyle(st)); story.extend([t, Spacer(1, 8)])

def figure(path, caption, frac=1.0):
    w, h = PILImage.open(path).size
    width = W * frac
    img = Image(str(path), width=width, height=width * h / w)
    story.append(KeepTogether([img, Paragraph(caption, cap)]))

def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("DV", 7.5); canvas.setFillColor(INK2)
    canvas.drawString(0.85 * inch, 0.55 * inch, "How the CNN and KNN compare NBA players · SMRTTECH 4AI3")
    canvas.drawRightString(letter[0] - 0.85 * inch, 0.55 * inch, f"page {doc.page}")
    canvas.restoreState()

R = Path("results")
# --------------------------------------------------------------------------------------------- title + intro
P("How the CNN and KNN compare NBA players", title)
P("A step-by-step guide to the SMRTTECH 4AI3 player-comparison project: the data, the two models, how the neural network "
  "was built, trained and tuned, and what the final test showed.", sub)
P("SMRTTECH 4AI3 · Mahir Nasar &amp; Viroz · November 2026", small)
story.append(Spacer(1, 6))
callout("The one-paragraph version",
        "We asked two computer models to find, for every NBA player since 1997, the five most similar players. "
        "The <b>KNN</b> describes each player with 32 hand-picked numbers and finds the closest lists. The <b>CNN</b> "
        "(a small neural network) learns its own 32-number description from season-by-season stats and shot locations. "
        "Neither model ever saw a hidden score called BPM. In the final test, both models' matches had BPM careers far "
        "closer to the player's own than random players did, and the CNN's matches were slightly closer than the KNN's: "
        "about 0.1 BPM on average, a small but measurable win that depends on which training run you look at.")

H1("1. The question")
P("Sports fans love comparisons: \"he plays like a young Paul Pierce.\" This project turns that into an engineering "
  "problem. <b>Given any player, find the 5 most similar players.</b> We built two very different machines to do it and "
  "then compared them fairly.")
bullets(["<b>KNN (k-nearest neighbours)</b>: a classic method. A person decides which numbers describe a player; the "
         "computer only measures distances. Nothing is learned.",
         "<b>CNN (convolutional neural network)</b>: a deep-learning method. The network decides for itself which "
         "patterns in a player's career matter, by practising on a cleverly designed task."])
P("But how do we know whose comparisons are better? There is no answer key for \"similar\". The trick is a "
  "<b>hidden clue</b>. We set aside one number that neither model is allowed to see, <b>Box Plus/Minus (BPM)</b>, "
  "and after the models make their choices we check it. BPM estimates how many points per 100 possessions a player "
  "adds compared with an average player (0 = average, higher = better). If a model's matches turn out to have BPM "
  "careers close to the player's own, even though the model never saw BPM, the model must have captured something real.")

# --------------------------------------------------------------------------------------------- data
H1("2. The data")
P("The data comes from a public Kaggle dataset of NBA statistics. We used regular seasons from 1996-97 onward (shot "
  "locations are only recorded from that season) and kept every player who debuted in 1997 or later and had at least "
  "two <i>qualified</i> seasons (500 minutes or more). That gives <b>1,207 players</b>, each with between 2 and 23 "
  "qualified seasons (median 6).")
H2("Three groups of players: practice, quiz and final exam")
P("The players were split once, at random, into three groups that never mix:")
table([["Group", "Players", "Used for", "School analogy"],
       ["Training", "844", "The CNN learns from these players.", "Homework with solutions"],
       ["Validation", "181", "Checking progress and choosing settings.", "Practice quizzes"],
       ["Test", "182", "Scored once, at the very end.", "The final exam"]], [0.16, 0.12, 0.42, 0.30])
P("Keeping the test group untouched until the end matters: if we peeked at test scores and adjusted things, the final "
  "number would be flattering and dishonest, like practising on the actual exam questions.")
H2("What each player looks like")
P("For every season we have <b>16 statistics</b>: scoring rate, how often the player uses possessions (usage), "
  "shooting efficiency, how often he shoots threes and free throws, his 2-point, free-throw and 3-point percentages, "
  "assist, turnover, offensive and defensive rebound, steal and block rates, fouls, and body weight. Every statistic is "
  "turned into a <b>z-score</b> within its season:")
callout("z-score", "z = (player's value − league average that season) ÷ (league standard deviation that season). "
        "A z-score of +2 means \"two standard deviations above average for that year\". This lets us compare eras fairly: "
        "taking 5 threes a game meant something very different in 1998 than in 2024.")
P("There is also a <b>shot chart</b>: the court is divided into a grid of 24 × 25 cells, and for each cell we "
  "store how often the player shoots there compared with the league, and how well he shoots there compared with the "
  "league. The shot chart covers the whole career (it is not split by season).")
P("Finally, BPM and every other \"all-in-one\" rating that is built from similar ingredients (OBPM, DBPM, VORP, Win "
  "Shares, PER, offensive and defensive rating) were <b>removed from all inputs</b>, so the hidden clue stays hidden.")

# --------------------------------------------------------------------------------------------- KNN
H1("3. How the KNN works")
P("The KNN turns each player into a single list of <b>32 numbers</b>, called a <b>vector</b>:")
bullets(["16 career-average statistics (each season's z-score, weighted by the minutes played that season),",
         "5 numbers for position (point guard, shooting guard, small forward, power forward, centre) and the age of the player's first season,",
         "10 shot-zone numbers: the share of shots and the efficiency at the rim, in the paint, from mid-range, "
         "from the corner three and from above-the-break three."])
P("Each number is z-scored, so no single feature dominates just because it is measured in bigger units.")
H2("Measuring similarity: cosine similarity")
P("Two players are compared with <b>cosine similarity</b>, the cosine of the angle between their two vectors:")
callout("Cosine similarity", "cos θ = (a · b) ÷ (|a| |b|), where a · b is the dot product (multiply matching entries "
        "and add them up) and |a| is the length of vector a. The result is between −1 and 1: <b>1 means the vectors point "
        "the same way</b> (same profile), 0 means unrelated, −1 means opposite. Only direction matters, not length.")
figure(FIG / "cosine.png", "Figure 1. Cosine similarity with only two features. Players A and B point in almost the same "
       "direction (cosine 0.99), so they are similar; Player C points elsewhere (cosine 0.54). The real KNN does exactly "
       "this, but in 32 dimensions.", 0.55)
P("To find a player's matches, the KNN computes his cosine similarity with all 1,206 other players and keeps the top 5. "
  "That's the whole method. It is fast, transparent and easy to explain. Its weakness is that <b>a person</b> decided "
  "which 32 numbers matter and gave them equal weight, and that career averages throw away the <i>shape</i> of a "
  "career (a player who improved steadily and one who peaked early can have the same average).")

# --------------------------------------------------------------------------------------------- CNN inputs
H1("4. What the CNN sees")
P("The CNN gets much richer input than the KNN. Instead of averages, it sees each player's whole career laid out as a "
  "grid, like a small image:")
bullets(["<b>Career grid</b>: 23 rows × 26 columns. The columns are ages 18 to 43. The rows (called <i>channels</i>) are "
         "the 16 season statistics, 5 position indicators, minutes played, and a row that says whether that season "
         "counts (a <i>mask</i>: 1 = qualified season, 0 = no season or under 500 minutes).",
         "<b>Shot chart</b>: 2 channels × 24 × 25 cells (frequency and efficiency compared with the league)."])
figure(FIG / "career_grid.png", "Figure 2. Paul Pierce's career grid (a validation player). Red = above league average "
       "that season, blue = below. You can see his heavy scoring and usage in his mid-20s and the decline at 38. Grey "
       "columns are ages with no qualified season. The strip on top shows how his seasons are split into two halves for "
       "training (Section 6).")
P("The CNN's job is to squeeze all of this into a <b>32-number summary</b> of the player (we call it <i>h</i>, or an "
  "<i>embedding</i>). After that, players are compared exactly as in the KNN: cosine similarity, top 5. <b>So the only "
  "difference between the two methods is who writes the 32 numbers</b>: a person (KNN) or a trained network (CNN).")

# --------------------------------------------------------------------------------------------- architecture
H1("5. Inside the CNN")
H2("Convolution: a sliding pattern detector")
P("A <b>convolution</b> slides a small window, called a <i>filter</i>, across the input. At each position it multiplies "
  "the numbers under the window by the filter's weights and adds them up. If the input matches the pattern stored in "
  "the filter, the result is large. Our first career filters are 3 seasons wide, so one filter might light up for "
  "\"three-point rate rising over three seasons\" and another for \"rebounding falling\". A second layer combines "
  "these into patterns about 5 seasons long. The shot chart uses the same idea in 2D: 3 × 3 filters that find local "
  "shooting patterns on the court.")
P("Three other building blocks appear:")
bullets(["<b>ReLU</b> sets negative values to zero, so a filter only \"speaks\" when its pattern is present.",
         "<b>Pooling</b> shrinks the data. Max-pooling keeps the strongest value in each 2 × 2 patch of the court. For the "
         "career, we take the <b>average over the seasons actually played</b> (a <i>masked</i> average). This treats "
         "short and long careers fairly and means the summary describes <i>what</i> a player did rather than <i>when</i>.",
         "<b>Dropout</b> randomly switches off 20% of the combined numbers during training, so the network cannot "
         "lean on any single one. It is turned off when the network is used for real."])
figure(FIG / "architecture.png", "Figure 3. The CNN. Two branches (career and shot chart) each end in a fixed-size list "
       "of numbers; these are joined and turned into the 32-number player summary h.")
P("The whole network has only <b>18,608 adjustable weights</b> (16,496 without the training-only part). Image "
  "networks often have millions; ours is deliberately tiny because we only have 844 training players, and a big "
  "network would simply memorise them.")

# --------------------------------------------------------------------------------------------- contrastive learning
H1("6. Teaching the CNN without an answer key")
P("Neural networks normally learn from labelled examples (\"this photo is a cat\"). We have no labels for "
  "\"similar players\". Instead we use <b>contrastive learning</b>, which invents a task that <i>does</i> have an answer:")
callout("The two-halves game", "Number each player's qualified seasons 1, 2, 3, ... Put the odd-numbered seasons in "
        "<b>half A</b> and the even-numbered seasons in <b>half B</b> (Figure 2, top strip). Show the network both halves "
        "of many players, shuffled. Its job: <b>for each half, find the other half of the same player.</b>")
P("The only way to win is to recognise what stays the same about a player from one set of seasons to another: his role, "
  "his style, his shot profile. Those are exactly the things that should make two <i>different</i> players similar. "
  "It is like learning to recognise a friend's handwriting from two different pages of their notes.")
H2("The loss: how wrong is the network?")
P("Training uses batches of 128 players, so 256 halves. For each half, the network scores its similarity with the other "
  "255 halves. These scores are turned into probabilities (the <i>softmax</i>), and the <b>loss</b> is −log(probability "
  "given to the correct partner). If the network is sure and right, the loss is near 0; if it guesses at random, the "
  "loss is ln(255) ≈ 5.5. We divide by that random-guess value, so a <b>normalized loss of 1 means random guessing "
  "and 0 means perfect</b>. (This loss is called NT-Xent or InfoNCE. Before the softmax, similarities are divided by "
  "a <i>temperature</i> of 0.1, which makes the network concentrate on the hardest wrong answers.)")
P("To make the game harder and the lessons more general, each training round also randomly hides 20% of the seasons "
  "in each half and randomly swaps which half is called A.")

# --------------------------------------------------------------------------------------------- shortcuts
H1("7. Shortcuts, and how we blocked them")
P("Neural networks are lazy in a precise sense: they take the easiest route that reduces the loss. Early experiments "
  "found three easy routes that have little to do with basketball:")
table([["Shortcut", "Why it works", "Our fix (random, during training)"],
       ["Body weight", "Weight barely changes during a career, so both halves share it. In an early prototype, weight "
        "alone matched 52% of players to their other half.", "Add noise to weight, and hide it completely in half "
        "of the views."],
       ["Position", "Usually the same every season.", "Hide position in half of the views."],
       ["Shot chart", "It covers the whole career, so it is identical in both halves: a perfect giveaway.",
        "Hide the chart in one of the two halves half the time, and add noise to it."]], [0.15, 0.47, 0.38])
P("The controls are random rather than permanent: the network may still use weight or position when they are there, "
  "but it cannot <i>depend</i> on them. We also made the progress check itself shortcut-free. In <b>validation</b>, "
  "half A has everything but half B has weight, position and the shot chart removed, so the only way to match B to A "
  "is through the season-by-season statistics.")
H2("Alarms")
P("The training program raises two alarms automatically. The <b>gap alarm</b> fires when the validation loss is more "
  "than 0.30 above the training loss: the network is getting good at the training game but not at the shortcut-free "
  "check, which is the fingerprint of a shortcut or of memorising. The <b>too-good alarm</b> fires if validation "
  "accuracy reaches 0.90, which would suggest that something leaked into half B. As a test, we deliberately gave the "
  "network the same shot chart in both halves: the gap alarm fired at epoch 6, exactly as designed. In the final "
  "models, neither alarm ever fired.")

# --------------------------------------------------------------------------------------------- training
H1("8. Training the CNN")
P("Training repeats four steps thousands of times:")
bullets(["<b>Forward pass</b>: run a batch through the network and compute the loss.",
         "<b>Backpropagation</b>: use calculus (the chain rule) to work out, for each of the 18,608 weights, which way "
         "to nudge it to lower the loss (its <i>gradient</i>).",
         "<b>Update</b>: move every weight a small step downhill. The size of the step is the <b>learning rate</b>. "
         "Think of walking down a foggy hill: steps that are too small take forever; steps that are too big overshoot "
         "the valley.",
         "One pass through all 844 training players (7 batches) is one <b>epoch</b>."])
P("We used an optimiser called <b>AdamW</b>, which adapts the step size for each weight and gently pulls weights toward "
  "zero (<i>weight decay</i>) to discourage memorising. The learning rate starts small, rises over the first 5 epochs "
  "(<i>warm-up</i>) and then decays smoothly to zero along a cosine curve, so the last epochs make only fine adjustments.")
H2("Progress measure: two-halves accuracy")
P("After every epoch, each of the 181 validation players' half A is compared with all 181 half B's. <b>Top-1 accuracy</b> "
  "is the fraction of players whose most similar half B is really their own. Random guessing would score 1/181 ≈ 0.006; "
  "our target was <b>0.65</b>.")
H2("Hardware and first checks")
P("Training ran on an Apple M2 laptop. A benchmark showed its graphics processor (\"MPS\") was <b>5.3 times faster</b> "
  "than its CPU for our network (12.5 versus 66.9 milliseconds per training step), so every run used the GPU; a full "
  "400-epoch run took about 1.4 minutes. Before trusting any result we ran two checks: with every shortcut control "
  "switched off, the training loss fell to 0.017, proving the network <i>can</i> learn; and a first normal run reached "
  "a validation top-1 of 0.72, matching an earlier prototype.")
figure(FIG / "training_curves.png", "Figure 4. The five final training runs. Left: training (grey) and validation (blue) "
       "loss fall together from 1.0 (random) to about 0.28, with no gap opening up. Right: validation accuracy passes the "
       "0.65 target and settles at about 0.70 to 0.75.")

# --------------------------------------------------------------------------------------------- study
H1("9. Choosing the settings: the parametric study")
P("Two settings matter most: the <b>learning rate</b> (step size) and the number of <b>epochs</b> (how long to train). "
  "They interact, because the learning-rate schedule stretches to fit the run length, so we tested every combination: "
  "5 learning rates (0.0001, 0.0003, 0.001, 0.003, 0.01, evenly spaced on a log scale) × 4 run lengths (50, 100, 200, "
  "400 epochs) × 3 seeds (Section 10) = <b>60 training runs</b>, which took 37 minutes.")
figure(R / "study/heatmap_val_top1.png", "Figure 5. Validation top-1 accuracy for every combination (mean ± standard "
       "deviation over 3 seeds). Brighter is better.", 0.72)
P("How to read it: the smallest learning rate (0.0001) learns too slowly; after 50 epochs it only reaches 0.34. The "
  "largest (0.01) takes steps that are too big and levels off around 0.60. The best combination is <b>learning rate "
  "0.0003 for 400 epochs: 0.722 ± 0.025</b>. It beat every other combination in every one of the three seeds (by 0.03 to 0.05 on average), "
  "so it is not a lucky single result. Other settings (batch size 128, temperature 0.1, dropout 0.2, weight decay 0.0001) "
  "were kept from the prototype.")
callout("An important rule", "Settings were chosen using <b>validation accuracy only</b>. BPM was never used to choose "
        "anything, and the test players were never looked at. Otherwise the final test would no longer be a fair exam.",
        TINT2, ORANGE)

# --------------------------------------------------------------------------------------------- seeds
H1("10. Seeds: why we trained five times")
P("Training involves randomness: the starting weights, the order of the batches, and which seasons and features get "
  "hidden. A <b>seed</b> is the starting number for the computer's random-number generator. Same seed, same randomness, "
  "identical result (we checked: rerunning a seed reproduces every number exactly). A different seed is the same recipe "
  "with different luck. Reporting one seed would be like judging a basketball shooter on a single game.")
P("The final model was trained with <b>5 seeds</b>:")
table([["Seed", "0", "1", "2", "3", "4", "Mean ± std"],
       ["Validation top-1", "0.724", "0.746", "0.696", "0.724", "0.707", "<b>0.719 ± 0.019</b>"]],
      [0.22, 0.1, 0.1, 0.1, 0.1, 0.1, 0.28])
P("The <b>standard deviation</b> (std) measures how much the seeds disagree. We also built an <b>ensemble</b>: for each "
  "player, the average of the five seeds' 32-number summaries. It scores 0.740, and is reported as an extra result.")
H2("Do different seeds pick the same matches?")
P("Only partly. Two seeds share on average <b>2.0 of each player's 5 matches</b>. That is 100 times more than chance "
  "(0.02), but far from identical. Most of the disagreement is shuffling among close candidates: 76% of one seed's top 5 "
  "appear in another seed's top 20 (out of 1,206 players), and about 3 matches per player are agreed by most seeds. "
  "For example, Stephen Curry gets Kyrie Irving, Damian Lillard and Ray Allen from all five seeds. This is why the "
  "main result is always reported as an average over seeds.")
figure(R / "diagnostics/seed_stability.png", "Figure 6. For each player, how many of the top-5 matches two seeds share "
       "(averaged over all 10 pairs of seeds). Chance would be 0.02.", 0.66)

# --------------------------------------------------------------------------------------------- ablations
H1("11. Ablations: taking parts away")
P("An <b>ablation</b> removes one part of a system and measures what changes. It is how you prove a part matters, "
  "rather than just claiming it. We trained four versions, 3 seeds each, with the final settings:")
figure(FIG / "ablations.png", "Figure 7. Validation accuracy for each version. Big dot = mean of 3 seeds, line = ± 1 "
       "standard deviation, small dots = individual seeds.", 0.9)
bullets(["<b>The shortcut controls are essential.</b> Without them, accuracy collapses from 0.72 to 0.18: the network "
         "learns to match halves by weight, position and the identical shot chart, which doesn't work on the "
         "shortcut-free check. The gap alarm fired in every one of these runs by epoch 10.",
         "<b>The identical shot chart alone is a strong shortcut</b> (0.72 → 0.44), which is why it must be hidden in one half.",
         "<b>Removing the shot chart changes accuracy very little</b> (0.713 vs 0.722, well within the seed spread). "
         "This does not mean the chart is useless: the validation check never shows the chart in half B, so it "
         "<i>cannot</i> reward the chart. Section 12 shows the chart does add information."])

# --------------------------------------------------------------------------------------------- what it learned
H1("12. What did the CNN learn?")
H2("Linear probes")
P("A <b>probe</b> asks: can a very simple formula (a straight-line fit) recover a known fact about a player from his 32 "
  "numbers? It is fitted on training players and tested on validation players. The score <b>R²</b> is the fraction of "
  "the fact's variation explained: 0 = no information, 1 = perfect.")
table([["Fact about the player", "Score (final model, 5 seeds)", "What it tells us"],
       ["3-point attempt rate", "R² 0.92 ± 0.02", "Shooting style is captured very well."],
       ["Assist %", "R² 0.90 ± 0.01", "So is playmaking."],
       ["Block %", "R² 0.85 ± 0.05", "And rim protection."],
       ["Weight", "R² 0.68 ± 0.01", "Present but not dominant: no weight shortcut. Without the controls it jumps to 0.90."],
       ["Position", "accuracy 0.67 (chance 0.24)", "The network figured out roles without being told."],
       ["Age of first season", "R² 0.19 ± 0.01", "Low on purpose: the summary describes how, not when."]],
      [0.26, 0.27, 0.47])
P("Probes also settled the shot-chart question: compared with the version without a chart, the full model's summary "
  "predicts a player's mid-range shot share much better (R² +0.13) and his paint and mid-range efficiency too "
  "(+0.17 and +0.15), in every seed. The chart adds real shot-profile information that the season stats lack.")
story.append(CondPageBreak(4.6 * inch)); H2("A map of all players")
figure(R / "diagnostics/umap_position.png", "Figure 8. The 32-number summaries of all 1,207 players squashed onto a 2D "
       "map (a technique called UMAP that keeps neighbours near each other), coloured by position. Point guards form "
       "their own island, centres and power forwards sit at the other end, and wings run in between. Nobody told the "
       "network what a position is.", 0.62)
H2("One design decision: summarising a whole career")
P("During training the network only ever sees <i>halves</i>, where no two played seasons are next to each other. A "
  "whole career mostly has back-to-back seasons (79% of them), which the network never saw. Feeding it whole careers "
  "made the summaries worse at finding a player's own halves (0.657 instead of 0.713 on validation, measured on an earlier model). So each player's "
  "final summary is the <b>average of his two half-summaries</b>: every season is used, and the network only sees the "
  "kind of input it was trained on.")

# --------------------------------------------------------------------------------------------- final test
H1("13. The final exam: the BPM hidden-clue test")
H2("How the score works")
P("For a test player and one of his matches, we look at every age at which <b>both</b> played a qualified season and "
  "average the difference in BPM (ignoring the sign). We average that over his 5 matches, then over all 182 test "
  "players. <b>Lower is better</b>: it means the matches' BPM careers track the player's own. Two <b>baselines</b> put "
  "the numbers in context: <b>random</b> (5 random players) and <b>same position</b> (5 random players at the same "
  "position, the obvious fan shortcut).")
H2("Checking the ruler first")
P("Before using the test, we checked it on validation players. Random summaries scored the same as the random baseline "
  "(difference −0.10, uncertainty range −0.23 to +0.04, which includes zero), and a cheating \"oracle\" built from BPM "
  "itself scored 1.45 against random's 2.85. So the test measures what it should.")
H2("Uncertainty: bootstrap confidence intervals")
P("With 182 test players, a slightly different set of players would give slightly different numbers. A <b>bootstrap</b> "
  "estimates how much: resample the 182 players with replacement 2,000 times, recompute the score each time, and "
  "keep the middle 95%. That range is the <b>95% confidence interval</b> (CI). To compare two models we use a "
  "<b>paired</b> comparison: the difference between the two models <i>for each player</i>, then the average and its CI. "
  "If the CI does not include 0, the difference is unlikely to be luck.")
callout("Run once", "The plan (which models, which baselines, which comparisons) was written down and committed "
        "<i>before</i> the test was run. The test was then run exactly once, and nothing was changed afterwards.",
        TINT2, ORANGE)
H2("Results")
figure(R / "final/test_eval/test_scores.png", "Figure 9. Final test results (lower is better), with 95% confidence "
       "intervals.", 0.8)
table([["Model", "Score (lower is better)", "95% CI"],
       ["CNN, 5 seeds (main result)", "2.00 ± 0.10 (seeds 2.03, 1.90, 2.16, 1.98, 1.93)", "—"],
       ["CNN ensemble", "1.99", "1.88 to 2.10"],
       ["KNN", "2.10", "2.00 to 2.21"],
       ["Same-position baseline", "2.74", "2.61 to 2.89"],
       ["Random baseline", "2.77", "2.64 to 2.91"]], [0.32, 0.43, 0.25], bold_rows=(1,))

# --------------------------------------------------------------------------------------------- comparison
H1("14. CNN versus KNN")
table([["Comparison (same 182 players)", "Difference", "95% CI", "Meaning"],
       ["CNN (average of seeds) − random", "−0.77", "−0.87 to −0.67", "CNN far better than random"],
       ["KNN − random", "−0.68", "−0.79 to −0.56", "KNN far better than random"],
       ["CNN (average of seeds) − KNN", "<b>−0.10</b>", "<b>−0.18 to −0.01</b>", "CNN better, just"],
       ["CNN ensemble − KNN", "−0.11", "−0.21 to −0.01", "same answer"]], [0.36, 0.14, 0.22, 0.28])
bullets(["<b>Both models make meaningful comparisons.</b> Neither saw BPM, yet both beat random by a wide margin.",
         "<b>Position alone is almost useless</b> for BPM (2.74 vs 2.77 for random). Both models go far beyond it.",
         "<b>The CNN is better on average, by a small margin</b>: its matches are about 0.10 BPM closer (about 5%), and "
         "its improvement over random is about 14% larger than the KNN's (0.77 vs 0.68).",
         "<b>It depends on the seed.</b> Three of the five CNN seeds beat the KNN clearly; two are statistically tied "
         "(one is slightly worse on average). The spread between seeds (0.10) is as big as the CNN-KNN gap."])
H2("Side by side")
table([["Player", "CNN (ensemble) top 5", "KNN top 5"],
       ["Paul Pierce", "Jayson Tatum, Anthony Edwards, Gordon Hayward, Kawhi Leonard, Kevin Durant",
        "Paul George, Danny Granger, Jayson Tatum, Gordon Hayward, Kevin Durant"],
       ["Stephen Curry", "Kyrie Irving, Ray Allen, Jason Terry, Jamal Murray, Jamal Crawford",
        "Kyrie Irving, Steve Nash, Tyrese Haliburton, Isaiah Thomas, Jamal Murray"],
       ["Dwight Howard", "Rudy Gobert, Jarrett Allen, DeAndre Jordan, Mason Plumlee, Evan Mobley",
        "DeAndre Jordan, Jalen Duren, Tyson Chandler, Rudy Gobert, Greg Oden"],
       ["Tim Duncan", "Pau Gasol, Anthony Davis, Elton Brand, Christian Wood, Marc Gasol",
        "Amar'e Stoudemire, Anthony Davis, Al Jefferson, Pau Gasol, Jermaine O'Neal"]], [0.17, 0.43, 0.40])
P("The two models agree on some names but differ on most: on average a CNN seed and the KNN share fewer than 1 of 5 "
  "matches. Both lists usually look sensible to a fan, which is exactly why we need the hidden-clue test rather than "
  "the eye test. (Only training and validation players are shown; test players were kept out of all inspection.)", small)

# --------------------------------------------------------------------------------------------- conclusions
H1("15. Conclusions and limitations")
P("<b>Does a deep-learning model produce more meaningful player comparisons than a classical one? Modestly, yes.</b> "
  "On average the CNN's matches had BPM careers about 0.10 closer than the KNN's, and that difference is distinguishable "
  "from zero for the seed-averaged CNN and the ensemble. But the margin is small next to how much both models beat the "
  "baselines, and an individual CNN training run is not guaranteed to win.")
story.append(CondPageBreak(2.2 * inch)); P("Things to keep in mind:")
bullets(["<b>Coverage.</b> A match only counts if the two players share an age. The CNN's matches share an age less often "
         "(86-88% of pairs) than the KNN's (93%), probably because the KNN uses the age of a player's first season and "
         "the CNN deliberately ignores timing. The CNN is therefore scored on slightly fewer pairs.",
         "<b>BPM is not fully independent.</b> It is calculated from box-score statistics similar to our inputs.",
         "<b>Small data.</b> 844 training players is very little for deep learning; the network was kept tiny and "
         "heavily protected against memorising, and seed-to-seed variation remains noticeable.",
         "<b>Career-level shot charts.</b> Per-season shot charts would let each half carry its own chart; the data for "
         "that was not available."])
P("The engineering lessons generalise: define success with a measurement the model cannot cheat on, look for shortcuts "
  "and block them, test parts by removing them, repeat experiments with several seeds, and score the final exam once.")

H2("Glossary")
table([["Term", "Meaning"],
       ["Vector / embedding", "A list of numbers describing something; here, a player's 32-number summary."],
       ["Cosine similarity", "How closely two vectors point in the same direction (1 = same, 0 = unrelated)."],
       ["z-score", "How many standard deviations a value is above or below the average."],
       ["Convolution / filter", "A small window of weights slid across the input to detect a pattern."],
       ["Loss", "A number measuring how wrong the network is; training tries to make it small."],
       ["Learning rate", "The step size used when adjusting weights."],
       ["Epoch / batch", "One pass through all training players / a group of players processed together."],
       ["Overfitting", "Memorising the training data instead of learning patterns that carry over to new players."],
       ["Shortcut", "An easy cue that solves the training task without learning what we want."],
       ["Seed", "The starting number for the random-number generator; different seeds give different training luck."],
       ["Ablation", "Removing a part of the system to measure what it contributes."],
       ["Validation / test set", "Players used to check progress / players used once for the final score."],
       ["Confidence interval", "A range of plausible values for the true score, given that we only have a sample of players (built with the bootstrap here)."]],
      [0.24, 0.76])

doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                        topMargin=0.8 * inch, bottomMargin=0.85 * inch, title="How the CNN and KNN compare NBA players",
                        author="Mahir Nasar & Viroz", subject="SMRTTECH 4AI3 project guide")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
