"""calchi.py — le tracce dell'inglese nell'italiano generato.

I modelli scrivono l'italiano pensando in inglese: il grosso dei dati con cui
sono addestrati è inglese, e anche quando rispondono in italiano ne portano
dietro le parole (i calchi semantici), i giri di frase e qualche abitudine di
sintassi e di tipografia. Una persona che scrive in italiano ne usa qualcuno;
un testo generato li mette tutti insieme.

Ogni gruppo è una famiglia di spie, contata per 1.000 parole. Il peso di ogni
famiglia non si decide qui: lo impara il classificatore sui dati etichettati,
e una famiglia che non distingue niente prende peso zero.

Ogni voce ha una spiegazione breve, quella che la pagina mostra accanto alla
frase evidenziata.
"""
from __future__ import annotations

import re

# (chiave, spiegazione, regex). Le regex girano con re.I salvo dove serve il
# maiuscolo (Title Case), e quelle hanno il flag dentro.
CALCHI: list[tuple[str, str, str]] = [
    # --- calchi semantici: la parola italiana col significato inglese -------
    ("giocare_ruolo", "«giocare un ruolo» ricalca «to play a role»: in italiano si svolge",
     r"\bgioc\w* (?:un |il |questo |quel )?ruolo\b"),
    ("indirizzare", "«indirizzare un problema» ricalca «to address»: si affronta",
     r"\bindirizz\w+ (?:il |i |le |la |questi |queste |un |una )?(?:problem|sfid|questio|criticit|esigenz|bisogn)\w*"),
    ("realizzare_che", "«realizzare che» ricalca «to realize»: ci si rende conto",
     r"\brealizz\w+ che\b"),
    ("impattare", "«impattare» e «avere un impatto» ricalcano «to impact»",
     r"\bimpatt(?:a|ano|are|ato|ata|ati|ate|erà|eranno)\b|\b(?:un|l')\s?impatto (?:significativ|profond|positiv|notevol|duratur|reale)\w*"),
    ("supportare", "«supportare» al posto di sostenere o aiutare",
     r"\bsupport(?:a|ano|are|ando|ato|ata|ati|ate|erà|eranno|iamo)\b"),
    ("focalizzarsi", "«focalizzarsi su» ricalca «to focus on»",
     r"\bfocalizz\w+"),
    ("robusto", "«robusto» detto di un sistema o di un metodo ricalca «robust»",
     r"\b(?:soluzion|sistem|approcc|metod|framework|struttur|architettur|strategi|base)\w* robust\w*|\brobust\w* (?:soluzion|sistem|approcc|metod|struttur|strategi)\w*"),
    ("chiave_agg", "«chiave» come aggettivo («ruolo chiave», «aspetti chiave») ricalca «key»",
     r"\b(?:ruol|aspett|fattor|punt|element|concett|temi|tema|elemento|sfid|caratteristic|component)\w* chiave\b"),
    ("cruciale", "«cruciale» è il «crucial» che i modelli mettono dappertutto",
     r"\bcrucial[ei]\b"),

    # --- calchi fraseologici: il giro di frase tradotto --------------------
    ("vale_la_pena_notare", "«è importante notare» e «vale la pena sottolineare» ricalcano «it's worth noting»",
     r"\b(?:è|e') (?:importante|fondamentale|essenziale|utile|cruciale) (?:notare|sottolineare|ricordare|considerare|evidenziare)\b"
     r"|\bvale la pena (?:di )?(?:notare|sottolineare|ricordare|menzionare|evidenziare)\b"),
    ("panorama", "«nel panorama» e «nel mondo di oggi» ricalcano «in today's landscape»",
     r"\bnel(?:l'attuale)? panorama\b|\bnell'(?:attuale|odierno) panorama\b|\bnel mondo (?:di oggi|odierno|moderno|frenetico)\b"
     r"|\bnell'era (?:digitale|moderna|dell)\w*|\bal giorno d'oggi\b"),
    ("in_evoluzione", "«in continua evoluzione» ricalca «ever-evolving»",
     r"\bin (?:continua|costante|rapida|perenne) (?:evoluzione|trasformazione|crescita|cambiamento)\b"),
    ("viaggio", "«un viaggio» e «intraprendere un percorso» per dire un'esperienza ricalcano «journey»",
     r"\b(?:intrapren\w+|inizi\w+|accompagn\w+) (?:un|il|questo|nel) (?:viaggio|percorso)\b|\bun viaggio (?:attraverso|alla scoperta|nel|nella|verso)\b"),
    ("immergersi", "«immergiamoci», «addentriamoci», «esploriamo» ricalcano «let's dive in», «delve», «explore»",
     r"\b(?:immergiamoci|tuffiamoci|addentriamoci|esploriamo|scopriamo insieme|approfondiamo|esploreremo|esplorerò)\b"),
    ("sbloccare", "«sbloccare il potenziale» e «sfruttare appieno» ricalcano «unlock», «leverage», «harness»",
     r"\bsblocc\w+ (?:il |tutto il )?(?:potenzial|vantagg|possibilit|valor)\w*|\bsfrutt\w+ (?:appieno|al meglio|il potenziale)\b"),
    ("navigare", "«navigare le complessità» ricalca «to navigate»",
     r"\bnavig\w+ (?:le |la |tra le |fra le |nelle |nel |attraverso )?(?:complessit|sfid|difficolt|incertezz|mondo|panorama|acque)\w*"),
    ("arazzo", "«arazzo», «mosaico», «testimonianza», «faro» sono le metafore inglesi («tapestry», «testament», «beacon»)",
     r"\b(?:un |il |questo |ricco )?arazzo\b|\b(?:è |sono )?(?:una )?testimonianza (?:del|della|dell'|di)\b|\bun faro (?:di|per)\b|\bnel regno (?:del|della|di)\b"),
    ("abbracciare", "«abbracciare il cambiamento» ricalca «to embrace»",
     r"\babbracci\w+ (?:il cambiament|l'innovazion|la sfid|le nuov|la tecnologi|il futur|la diversit)\w*"),
    ("senza_soluzione", "«senza soluzione di continuità» e «in modo fluido» ricalcano «seamless»",
     r"\bsenza soluzione di continuit\w+|\b(?:in modo|in maniera) (?:fluid|sinergic|olistic)\w+|\bperfettamente integrat\w+"),
    ("olistico", "«olistico», «sinergia», «a 360 gradi», «sfaccettato» vengono dal gergo aziendale inglese",
     r"\bolistic\w+|\bsinergi\w+|\ba 360 gradi\b|\b(?:multi)?sfaccettat\w+|\bpoliedric\w+|\bsfumatur\w+"),
    ("gamma", "«un'ampia gamma di», «una miriade di» ricalcano «a wide range of», «a myriad of»",
     r"\bun'?\s?(?:ampia|vasta|ricca) (?:gamma|varietà|serie|selezione) di\b|\buna miriade di\b|\buna pletora di\b"),
    ("elevare", "«elevare» e «potenziare» l'esperienza ricalcano «elevate», «empower»",
     r"\belev\w+ (?:la |il |l')?(?:tua |vostra |sua )?(?:esperienz|qualit|livell|business|carrier)\w*|\bpotenzi\w+ (?:le persone|i team|gli utenti|la tua)\b"),
    ("in_termini_di", "«in termini di» ricalca «in terms of»",
     r"\bin termini di\b"),
    ("in_definitiva", "«in definitiva», «in ultima analisi» chiudono come «ultimately»",
     r"\bin (?:definitiva|ultima analisi)\b"),

    # --- l'assistente che parla: aperture e chiusure da chat ----------------
    ("chat_apertura", "apertura da assistente («Certo!», «Ottima domanda!», «Ecco …»)",
     r"(?:^|\n)\s*(?:certo|certamente|assolutamente|ottima domanda|bella domanda|con piacere|perfetto)[!,.]"),
    ("chat_chiusura", "chiusura da assistente («Spero che ti sia utile», «Fammi sapere se…»)",
     r"\bspero che (?:questo|queste|questa|ti|vi|le|possa)\b[^.\n]{0,40}\b(?:utile|util[ei]|aiut)\w*|\bfammi sapere se\b|\bse hai (?:altre|ulteriori) domande\b|\bnon esitare a\b"),
    ("modello_linguistico", "il modello che parla di sé («come intelligenza artificiale», «come modello linguistico»)",
     r"\bcome (?:un )?(?:modello (?:linguistico|di linguaggio)|intelligenza artificiale|assistente virtuale|ia)\b,"),

    # --- sintassi: l'ordine inglese --------------------------------------
    ("questo_soggetto", "«Questo permette», «Questo significa» a inizio frase ricalcano «This allows», «This means»",
     r"(?:^|[.!?]\s+)(?:questo|ciò) (?:permette|consente|significa|rende|garantisce|aiuta|porta|include|offre|dimostra|evidenzia|sottolinea)\b"),
    ("gerundio_risultato", "«…, rendendolo / garantendo / offrendo» in coda alla frase ricalca la participiale inglese («…, making it»)",
     r",\s(?:rendendo|garantendo|offrendo|permettendo|consentendo|assicurando|contribuendo|favorendo|sottolineando|evidenziando|dimostrando)\w*\b"),
    ("connettivo_iniziale", "frasi che cominciano con «Inoltre», «Tuttavia», «Infine», «Pertanto» una dopo l'altra",
     r"(?:^|[.!?]\s+)(?:inoltre|tuttavia|infine|pertanto|in sintesi|in conclusione|in sostanza|di conseguenza|allo stesso modo),"),
    ("virgola_oxford", "la virgola prima di «e» nell'ultimo elemento di un elenco è inglese («A, B, and C»)",
     r"\b[\wàèéìòù']+, [\wàèéìòù']+(?: [\wàèéìòù']+)?, e (?!poi\b|quindi\b|infatti\b|così\b|allora\b)[\wàèéìòù']+"),
    ("possessivo", "«il tuo», «la tua» dove l'italiano lascia l'articolo solo ricalca «your»",
     r"\b(?:il|la|i|le|del|della|dei|delle|al|alla|nel|nella|sul|sulla|per il|per la) (?:tuo|tua|tuoi|tue|vostro|vostra|vostri|vostre)\b"),

    # --- tipografia ------------------------------------------------------
    ("title_case", "titoli con Ogni Parola Maiuscola: in italiano la maiuscola va solo alla prima",
     r"(?m)^(?:#+\s*)?(?:[A-ZÀ-Ù][a-zà-ù']+\s+){2,}(?:[A-ZÀ-Ù][a-zà-ù']+)\s*:?\s*$"),
    ("trattino_lungo", "il trattino lungo «—» come pausa nella frase è un'abitudine inglese",
     r"\s—\s|\s–\s"),
    ("grassetto_md", "etichette in grassetto all'inizio delle righe («**Etichetta:** …»)",
     r"(?m)^\s*(?:[-*•]\s*|\d+[.)]\s*)?\*\*[^*\n]{2,60}\*\*:?"),
]

_COMPILATI = [
    (k, spiega, re.compile(p) if p.startswith("(?m)") and "A-ZÀ" in p else re.compile(p, re.I))
    for k, spiega, p in CALCHI
]
SPIEGAZIONI = {k: s for k, s, _ in CALCHI}


def trova(t: str) -> list[tuple[str, int, int]]:
    """Ogni calco trovato: (chiave, inizio, fine) nel testo."""
    out = []
    for k, _, rx in _COMPILATI:
        for m in rx.finditer(t):
            out.append((k, m.start(), m.end()))
    return out


def conta(t: str, n_parole: int) -> dict[str, float]:
    """Calchi per 1.000 parole, una chiave per famiglia (zero compresi)."""
    n = max(n_parole, 1)
    c = {k: 0 for k, _, _ in CALCHI}
    for k, _, _ in trova(t):
        c[k] += 1
    return {k: v * 1000 / n for k, v in c.items()}
