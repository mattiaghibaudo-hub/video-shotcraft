# Chissà — short con testo e sfondi generativi

Brano: "Chissà" di Gera Quellovero (https://youtu.be/XDhEYAbtHaM).

**Stato:** la pipeline è pronta e provata su un audio segnaposto (`make_demo.py`: beat sintetico più voce TTS, non la canzone).
Il brano vero non è nel repo: da questo ambiente YouTube blocca il download (HTTP 429), quindi va caricato a mano in `audio/`.

## Uso

```
python3 lyric_shorts.py audio/chissa.mp3 --lyrics audio/chissa_testo.txt \
    --count 3 --dur 25 --title "CHISSÀ" --artist "GERA QUELLOVERO" --name chissa
```

- `--lyrics`: il testo ufficiale, una riga per verso. È fortemente consigliato: sul rap con la base sotto Whisper sbaglia parole.
  Il testo viene allineato sui tempi di Whisper e le righe del file diventano gli a capo a schermo.
- `--starts 32,71.5,118`: inizi scelti a mano. Senza questa opzione lo script sceglie i segmenti da solo, in base a energia, presenza della voce e ritornello (trigrammi che si ripetono).
- `--styles smoke,tiles`: stili di sfondo, assegnati a rotazione ai vari short.
- La trascrizione viene salvata in `audio/<nome>.words.json`. Le esecuzioni successive non la rifanno.

## Look

- La palette viene dalla copertina: nero caldo, oliva, ambra delle piastrelle, crema. Sopra c'è grana, polvere e graffi da pellicola, più un light leak caldo.
- `smoke`: fumo con domain warping. La velocità segue il volume, la deformazione segue i bassi e i lampi seguono gli attacchi.
- `tiles`: il pavimento a piastrelle della copertina visto dall'alto. Una pozza di luce si muove sopra, le ombre ricordano le figure e alcune piastrelle si accendono sugli attacchi.
- Testo karaoke parola per parola, con la parola cantata in ambra. È posizionato al 60% dell'altezza e lontano dal bordo destro, la zona sicura di TikTok, Reels e Shorts.
- Uscita: 1080×1920, 30 fps, audio normalizzato a -14 LUFS, dissolvenza audio finale di 1,2 s.
