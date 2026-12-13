# Chissà — short con testo e sfondi generativi

Brano: "Chissà" di Gera Quellovero (https://youtu.be/XDhEYAbtHaM).

**Stato:** 3 short renderizzati da `audio/chissa.mp3` (caricato dall'utente; non è nel repo, come i render in `build/`):

| file | pezzo | stile | contenuto |
|---|---|---|---|
| chissa_short01.mp4 | 47.6 → 72.1 s | smoke | pre-ritornello + ritornello ("Chissà se questa sarà la mia vita") |
| chissa_short02.mp4 | 107.35 → 135.4 s | tiles | seconda strofa ("Scrivere mi fa bene…") |
| chissa_short03.mp4 | 14.3 → 39.0 s | smoke | prima strofa ("Mamma che casino…") |
| chissa_short04.mp4 | 138.9 → 164.6 s | rain | secondo ritornello, pioggia sul vetro di notte con le luci sfocate |
| chissa_short05.mp4 | 47.6 → 72.1 s | lamp | primo ritornello, lampione sotto la pioggia con una figura sola |
| chissa_short06.mp4 | 107.35 → 135.4 s | moon | seconda strofa, luna sul mare tra le nuvole |

Gli stili "sad" (rain, lamp, moon) usano blu freddi, niente graffi da pellicola e la parola cantata in azzurro.
Comando per 04–06:
```
python3 lyric_shorts.py audio/chissa.mp3 --lyrics audio/chissa_testo.txt \
    --starts 138.9:164.6,47.6:72.1,107.35:135.4 --styles rain,lamp,moon --first 4 \
    --title "CHISSÀ" --artist "GERA QUELLOVERO" --name chissa
```

`chissa_testo.txt` contiene il testo ricostruito confrontando due modelli Whisper (medium e large-v3-turbo). Le parole dubbie
sono "si somma non sembra che strilli" (Whisper sente "strigli") e "la mia Punto" (Whisper sente "punta").
Lo short del ritornello si ferma prima di "Sono stanco ma / piuttosto mi ammazzo": è stato scelto apposta.

Comando:
```
cp chissa_testo.txt audio/
python3 lyric_shorts.py audio/chissa.mp3 --lyrics audio/chissa_testo.txt \
    --starts 47.6:72.1,107.35:135.4,14.3:39.0 --styles smoke,tiles,smoke \
    --title "CHISSÀ" --artist "GERA QUELLOVERO" --name chissa
```

`make_demo.py` genera un audio segnaposto (beat più voce TTS) per provare la pipeline senza il brano.

## Uso

```
python3 lyric_shorts.py audio/chissa.mp3 --lyrics audio/chissa_testo.txt \
    --count 3 --dur 25 --title "CHISSÀ" --artist "GERA QUELLOVERO" --name chissa
```

- `--lyrics`: il testo ufficiale, una riga per verso. È fortemente consigliato: sul rap con la base sotto Whisper sbaglia parole.
  Il testo viene allineato sui tempi di Whisper e le righe del file diventano gli a capo a schermo.
- `--starts 32,71.5,118`: inizi scelti a mano. Senza questa opzione lo script sceglie i segmenti da solo, in base a energia, presenza della voce e ritornello (trigrammi che si ripetono).
- `--styles`: stili di sfondo, assegnati a rotazione ai vari short. Caldi: `smoke`, `tiles`. Sad: `rain`, `lamp`, `moon`.
- L'allineamento del testo è globale (Needleman-Wunsch). Il file del testo deve quindi contenere ogni ripetizione del ritornello, nell'ordine in cui viene cantata.
- La trascrizione viene salvata in `audio/<nome>.words.json`. Le esecuzioni successive non la rifanno.

## Look

- La palette viene dalla copertina: nero caldo, oliva, ambra delle piastrelle, crema. Sopra c'è grana, polvere e graffi da pellicola, più un light leak caldo.
- `smoke`: fumo con domain warping. La velocità segue il volume, la deformazione segue i bassi e i lampi seguono gli attacchi.
- `tiles`: il pavimento a piastrelle della copertina visto dall'alto. Una pozza di luce si muove sopra, le ombre ricordano le figure e alcune piastrelle si accendono sugli attacchi.
- Testo karaoke parola per parola, con la parola cantata in ambra. È posizionato al 60% dell'altezza e lontano dal bordo destro, la zona sicura di TikTok, Reels e Shorts.
- Uscita: 1080×1920, 30 fps, audio normalizzato a -14 LUFS, dissolvenza audio finale di 1,2 s.
