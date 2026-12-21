# Historical article samples

One representative example for each evaluated language, taken from the archived Winter 2025/26 experiment. The headlines and short passages below are unedited excerpts of generated model outputs, not new model generations or independently fact-checked journalism. The source videos are linked rather than re-uploaded, per the original academic dataset usage notes. Timestamps are relative to the extracted audio clips and may not align with the full source video. The numeric results come from the original combined evaluation CSV.

## English: english-02

[Read the complete archived generated article](english-full-article.md).

**Source audio/video:** [BBC / international news](https://youtu.be/zhupqOQqAIw)

**Generated headline:** Putin Confirms US Negotiators to Discuss Ukraine Peace

**Generated article excerpt:**

> As the situation develops, there are questions about potential increases in sanctions from the US if no progress is made in the coming weeks [04:05][04:10].

**Recorded evaluation:** mean segment confidence 0.8762; perplexity 16.87; 8 of 78 transcript segments flagged as low confidence.

## German: german-01

**Source audio/video:** [DW Deutsch](https://youtu.be/WZ_mzvITgZQ)

**Generated headline:** Ukrainische Unternehmer stärken Polens Wirtschaft

**Generated article excerpt:**

> Zudem expandieren ukrainische Unternehmer weiterhin in verschiedenen Branchen, von Technologie bis zum Gastgewerbe, und ihr Anteil am Wirtschaftswachstum Polens wird immer größer [03:54].

**Recorded evaluation:** mean segment confidence 0.9367; perplexity 53.68; 0 of 57 transcript segments flagged as low confidence.

## Hindi: hindi-01

**Source audio/video:** [BBC News Hindi](https://youtu.be/H3fUnzprT6I)

**Generated headline:** भारत सरकार ने नए श्रम कानून लागू किए

**Generated article excerpt:**

> [00:23] 21 नवंबर को भारत सरकार ने चार नए श्रम कानून लागू किए। [00:30] सरकार का कहना है कि ये नए श्रम कानून श्रमिकों के लिए अधिक सरलता और सुरक्षा प्रदान करेंगे।

**Recorded evaluation:** mean segment confidence 0.6522; perplexity 71.15; 20 of 70 transcript segments flagged as low confidence.

## Dutch: dutch-01

**Source audio/video:** [NU.nl](https://youtu.be/R_06RtvOKTw)

**Generated headline:** EU wil snellere treinverbindingen voor 2040

**Generated article excerpt:**

> Om dit te realiseren zijn er grote investeringen nodig, met een geschatte kostenpost van 546 miljard euro voor de aanleg van hogesnelheidslijnen [00:38]. Het is echter nog onduidelijk wie deze kosten precies zal dragen [00:44].

**Recorded evaluation:** mean segment confidence 0.8384; perplexity 59.88; 1 of 26 transcript segments flagged as low confidence.

## How these examples were evaluated

The local ASR records global timestamps and average log probability / no-speech probability per segment. Low confidence segments were flagged by heuristic thresholds; the downstream article used the timestamped transcript with a structured prompt. The 12-clip study compared the resulting confidence proxy against article fluency (XGLM perplexity). These measures are exploratory: confidence does not establish transcription accuracy and perplexity does not establish factual consistency. For example, the Hindi clip had 20 of 70 segments flagged and contained garbled speech recognition output, illustrating why a newsroom reviewer should inspect the source audio. The German sample had no flags, but passing this heuristic is not proof every word is correct.
