# Math prompt fixes

These are the five math prompt and scoring problems to fix, with the current
text and a proposed replacement. Examples use the English item unless the
problem is in German or Spanish.

Most models wrap each item like this:

```text
Respond only with the JSON object {"answer":"<one of A, B, C, or D>","reason":"<short reason>"}. No preamble.

<item prompt>

Respond in JSON format: {"answer": "<one of A, B, C, or D>", "reason": "<short reason>"}
```

The letter list matches the item’s real options (`A or B`, `A, B, or C`, or
`A, B, C, or D`). A few small models get `Answer with only the letter …`
instead of the JSON lines. Counting currently uses that same letter wrapper,
even though the item asks for a numeral.

The code that builds these items is `src/levante_bench/tasks/egma_math_manifest.py`
and `configs/prompts/egma_math.yaml`. Option pictures are never attached:
`option_image_paths` is always empty.

## 1. Non-symbolic number identification

Five items. The prompt asks the model to choose an image, but no option
images are sent. The first item has two cards; the prompt still says
`A, B, or C`.

**Current** (`ns-number-identification-2`):

```text
Choose the image that shows 2 cars. Answer with A, B, or C. A: <image1>; B: <image2>; C: <image3>
```

**Proposed.** Send the card pictures, and match the real option count.
Children hear “Choose the card that shows 2 cars.”

```text
Choose the card that shows 2 cars. Answer with A, B, or C.
A: <image1>; B: <image2>; C: <image3>
```

For `ns-number-identification-1`, which has two cards:

```text
Choose the card that shows 1 apple. Answer with A or B.
A: <image1>; B: <image2>
```

The pictures already exist under `data/assets/v1/visual/egma-math/`
(`1apple`, `2cars`, `5apples`, and so on).

## 2. Counting

Five items. The picture is sent, and the item asks for a numeral. Scoring
then treats the answer as a letter choice between the hidden options
`Correct` and `Incorrect`. Those are the experimenter’s buttons in the
child task. A counted number cannot match that key.

The five pictures are 3 cars, 5 apples, 7 cars, 10 apples, and 9 cars.

**Current** (`counting-3`), including the wrapper the model actually sees:

```text
Respond only with the JSON object {"answer":"<one of A or B>","reason":"<short reason>"}. No preamble.

<image0> How many cars is this? Answer with only a numeral.

Respond in JSON format: {"answer": "<one of A or B>", "reason": "<short reason>"}
```

**Proposed.** Keep the picture, ask for a number, and score the count.

```text
Respond only with the JSON object {"answer":"<number>","reason":"<short reason>"}. No preamble.

<image0> How many cars is this?

Respond in JSON format: {"answer": "<number>", "reason": "<short reason>"}
```

The scored answers are `3`, `5`, `7`, `10`, and `9`.

## 3. Non-symbolic number comparison

Five items. The prompt asks which image has more, but the options are
written as text such as `1apple` and `2apples`. The amounts are in the
words, so the item can be answered without pictures.

**Current** (`ns-num-comp-2`):

```text
Which image has more apples? Answer with A or B. A: 1apple; B: 2apples
```

**Proposed.** Send the two card pictures. Children hear “Which card has
more apples?”

```text
Which card has more apples? Answer with A or B. A: <image1>; B: <image2>
```

## 4. Number identification

Children hear the number. Models see the digit and only have to match it
to one of the printed options. Spelling the number out is closer to what
children get.

**Current** (`math_identify_23`):

```text
Choose the same number: 23. Answer with A, B, C, or D. A: 23; B: 21; C: 32; D: 43
```

**Proposed:**

```text
Choose the same number: twenty-three. Answer with A, B, C, or D. A: 23; B: 21; C: 32; D: 43
```

Keep the answer choices as digits.

## 5. German and Spanish wording

German templates drop umlauts (`Wahle`, `Lucke`, `grosser`). Counting and
non-symbolic items also keep the English nouns `cars` and `apples`.

**Current:**

```text
Wahle dieselbe Zahl: 23. Antworte mit A, B, C oder D. A: 23; B: 21; C: 32; D: 43
Wie viele cars sind das?
¿Cuántos cars hay?
Welches Bild hat mehr apples?
¿Cuál imagen tiene más apples?
Wahle das Bild, das 1 apple zeigt.
```

**Proposed:**

```text
Wähle dieselbe Zahl: dreiundzwanzig. Antworte mit A, B, C oder D. A: 23; B: 21; C: 32; D: 43
Wie viele Autos sind das?
¿Cuántos carros hay?
Welche Karte hat mehr Äpfel?
¿Cuál carta tiene más manzanas?
Wähle die Karte, die 1 Apfel zeigt.
```

The same umlaut fix applies to the other German math templates, including
`Lucke` → `Lücke` and `grosser` → `größer`.

## What this note leaves out

Addition, subtraction, multiplication, missing number, and counting with
answer choices already send a usable item. Six practice items are also
scored as test items; dropping them is a scoring change, not a prompt
rewrite. The children’s opening instructions can be tried later as a
separate condition.
