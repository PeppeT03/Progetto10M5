# ============================================================
# PROGETTO 10: cercare per significato
#
# 1. Un modello trasforma ogni frase in 384 numeri
# 2. FAISS conserva i numeri di tutte le frasi
# 3. Scriviamo una richiesta e FAISS trova le frasi piu' vicine
# ============================================================

import faiss                                        # per cercare tra i vettori
import numpy as np                                  # per i calcoli
import torch                                        # fa girare il modello
from transformers import AutoModel, AutoTokenizer   # il modello gia' addestrato

# --- IMPOSTAZIONI ---
NOME_MODELLO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUANTI_RISULTATI = 3  # quante frasi vogliamo come risposta

# Le frasi in cui cercare
FRASI = [
    "La tua auto sportiva è molto veloce in autostrada.",
    "Ho mangiato una mela rossa per merenda.",
    "Il nuovo telefono ha una fotocamera incredibile.",
    "Il veicolo a quattro ruote ha bisogno di benzina.",
    "Le azioni in borsa sono crollate ieri.",
    "Una dieta ricca di frutta e verdura fa bene alla salute.",
    "Pippi e' la ragazza migliore del mondo, non c'e' dubbio.",
]

# Le richieste da provare
RICHIESTE = [
    "Automobile rapida",
    "Voglio mangiare sano",
    "Chi e' la miglior ragazza al mondo?",
]


# --- IL MODELLO ---

# Il tokenizer divide le frasi in pezzi e da' un codice a ogni pezzo
tokenizer = AutoTokenizer.from_pretrained(NOME_MODELLO)

# Il modello e' gia' addestrato: lo usiamo senza cambiarlo
modello = AutoModel.from_pretrained(NOME_MODELLO)
modello.eval()


# Ogni frase diventa una fila di 384 numeri che ne riassume il significato
def frasi_in_numeri(frasi):
    # padding=True riempie i posti vuoti, come nel progetto 9
    pezzi = tokenizer(frasi, padding=True, truncation=True, return_tensors="pt")

    # no_grad: stiamo usando il modello, non lo stiamo addestrando
    with torch.no_grad():
        risposta = modello(**pezzi).last_hidden_state

    # Una fila di numeri per ogni pezzo: facciamo la media
    # La maschera toglie dal conto i posti vuoti
    maschera = pezzi["attention_mask"].unsqueeze(-1)
    somma = (risposta * maschera).sum(dim=1)
    quanti = maschera.sum(dim=1)
    return (somma / quanti).numpy()


# La stessa funzione del progetto 6: qui serve per il controllo finale
def similarita_coseno(vettore1, vettore2):
    in_comune = np.dot(vettore1, vettore2)
    lunghezza1 = np.linalg.norm(vettore1)
    lunghezza2 = np.linalg.norm(vettore2)
    return in_comune / (lunghezza1 * lunghezza2)


# --- RIEMPIAMO L'ARCHIVIO ---

numeri_frasi = frasi_in_numeri(FRASI)

# Portiamo tutti i vettori a lunghezza 1
# Cosi' il calcolo di FAISS diventa proprio la similarita' coseno
faiss.normalize_L2(numeri_frasi)

# IndexFlatIP = archivio che confronta la richiesta con tutte le frasi
archivio = faiss.IndexFlatIP(numeri_frasi.shape[1])
archivio.add(numeri_frasi)
print("Frasi nell'archivio:", archivio.ntotal)


# --- LA RICERCA ---

def cerca(richiesta):
    # Anche la richiesta diventa una fila di numeri, nello stesso modo
    numeri_richiesta = frasi_in_numeri([richiesta])
    faiss.normalize_L2(numeri_richiesta)

    # voti = quanto sono simili, posizioni = quali frasi sono
    voti, posizioni = archivio.search(numeri_richiesta, QUANTI_RISULTATI)

    # [0] perche' abbiamo fatto una sola richiesta
    risultati = []
    for voto, posizione in zip(voti[0], posizioni[0]):
        risultati.append((float(voto), FRASI[posizione]))
    return risultati


for richiesta in RICHIESTE:
    print("\nRICHIESTA:", richiesta)
    for voto, frase in cerca(richiesta):
        print(f"{voto:.2f}  {frase}")


# --- CONTROLLO ---

# Il voto di FAISS deve essere uguale a quello della nostra funzione
voto_faiss, frase_trovata = cerca(RICHIESTE[0])[0]
numeri = frasi_in_numeri([RICHIESTE[0], frase_trovata])
voto_nostro = similarita_coseno(numeri[0], numeri[1])
print(f"\nCONTROLLO  FAISS: {voto_faiss:.4f}  Nostro calcolo: {voto_nostro:.4f}")