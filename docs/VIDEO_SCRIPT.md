# Demo video — 2:30 shooting script

NOVA Track C asks for a 2–3 minute video on a public YouTube or Drive link,
showing the working prototype and the presentation. This is a shot-by-shot
plan for a single screen recording plus voiceover.

**Do not film a slideshow.** Judges watching forty submissions have already
read your deck. The only thing the video adds is proof the thing runs.

---

## Before you record

```bash
umbra serve                     # or open dist/index.html
```

1. Full-screen the browser at **1920×1080**. Hide bookmarks, close other tabs.
2. Set the study area to **Mysuru**, layer to **Heat stress**, budget to the
   far-left position. That is frame one.
3. Do one silent practice pass of the whole interaction. Slider drags look
   nervous on the first take.
4. Record **video first, narration after.** Trying to talk and drive at the
   same time produces both a shaky cursor and a breathless voice.
5. Record at 60fps if your tool allows — the slider re-ranking is the moment
   that sells the project and it should look fluid.

---

## The script

Timings are cumulative. Word counts assume roughly 150 wpm, which is a calm
presentation pace — resist speeding up.

### 0:00–0:18 · The stakes

> **On screen:** Heat-stress layer, slow zoom from the whole city toward the
> dense core. No UI interaction.

> "Every pre-monsoon afternoon, this city splits into two cities. Eighteen
> degrees separate its hottest block from its coolest one, on the same day,
> under the same sun. The difference isn't weather. It's what we built. And
> the people standing in the hottest part of it — construction crews, street
> vendors, anyone whose work is outdoors — are the people our planning data
> never sees."

### 0:18–0:38 · Why existing tools stop short

> **On screen:** Hover a cell in the hot core so the popup opens, showing
> surface temperature, WBGT, residents, outdoor workers.

> "Heat maps like this one already exist. A municipality can see exactly
> where it's hot. What it still can't answer is the only question that
> matters when the budget meeting starts: where do we spend? Temperature
> alone can't tell you, because the hottest pixel in a city is very often an
> empty warehouse roof."

### 0:38–0:58 · Exposure, not temperature

> **On screen:** Click **Exposure risk**. Let the transition land — the
> uniform orange collapses into a glowing core with road corridors.

> "So we weight heat by the people standing in it. Residents, and outdoor
> workers at over three times the weight, because they accumulate far more
> exposure-hours in peak heat. Watch what that does. The empty edges go dark.
> What's left glowing is where heat and people actually collide."

### 0:58–1:30 · The model — say the number

> **On screen:** Point at the header strip showing cells, MAE and R². Then
> click **Cooling plan** at a low budget so a handful of blue cells appear.

> "Underneath is a gradient-boosted model that learns land surface
> temperature from urban form — vegetation, built fraction, albedo, sky view.
> Held out on spatial blocks, not a random split, because neighbouring
> hexagons leak, it lands at zero point eight four degrees mean absolute
> error against a two point four five degree baseline. And because the model
> is learned rather than assumed, we can ask it counterfactuals: what does
> this block become if canopy cover triples? That prediction is what every
> recommendation is built on."

### 1:30–2:05 · The optimiser — the money shot

> **On screen:** **Drag the budget slider slowly from left to right.** Let
> the blue plan cells multiply, the stat tiles climb, the marginal-return
> curve fill, the ranked list rewrite itself. Do not talk over the first two
> seconds of this. Let it move.

> "Now the part that makes this a planning tool instead of another map. Give
> it a budget. It scores every cell against every intervention — canopy, cool
> roofs, shade structures, water — prices each one including mobilisation,
> drops anything below a deployable size, and ranks what's left by degrees of
> heat stress removed per person per rupee. Four crore buys fifteen projects
> and ninety-two thousand person-degrees of relief. Sixteen crore buys
> fifty-three. And the curve tells you where the next crore stops paying for
> itself."

### 2:05–2:20 · A real recommendation

> **On screen:** Click the top-ranked item in the list; the map flies to it.
> Click the cell to open the plan popup showing before → after.

> "Every line is a specific project on a specific block, with a cost, a
> predicted before-and-after, and the number of people it protects. That's
> not a heat map. That's a tender document."

### 2:20–2:30 · Close

> **On screen:** Zoom back out to the full plan view.

> "Free satellite data. Any city on Earth. UMBRA — we know where it's hot.
> Now we know where to spend."

---

## If you have 3:00 rather than 2:30

Add a 20-second beat after the model section: switch the study area to
**Dubai** and let it rebuild. It demonstrates the pipeline is not hardcoded to
one city, and it is a direct nod to the finale venue. One line of narration:
*"Same pipeline, different continent, different currency — four thousand
hexagons over Dubai, and the plan reprices itself in dirhams."*

## Tone notes

- **Do not oversell.** Say "predicted" and "estimated", never "will reduce".
  A judge who works in remote sensing will trust you more for it, and the
  README's honest-limitations section backs you up if they ask.
- **Say one number well** rather than five badly. The MAE is the number.
- Silence under the slider drag is the most persuasive part of the video.
  Don't fill it.
- The header strip says `synthetic surface` on every frame. **Mention it
  once**, in the model section — "shown here on a generated surface so the
  demo runs offline; the satellite path is in the repo." Owning it in one
  clause costs four seconds and removes the single question most likely to
  sink you in Q&A.

## Deliverable checklist

- [ ] 1920×1080, under 3:00
- [ ] Uploaded unlisted or public on YouTube (Drive links expire and break)
- [ ] Captions on — judges may watch muted
- [ ] First 5 seconds work without audio
- [ ] Repo link and live demo link in the video description
