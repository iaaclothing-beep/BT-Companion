from owlready2 import *
import os

ONTO_PATH = os.path.join(os.path.expanduser("~"), "Desktop", "companion symbolic - windows", "ontology", "companion.owl")
os.makedirs(os.path.dirname(ONTO_PATH), exist_ok=True)

onto = get_ontology("http://companion.local/onto#")

with onto:

    class Intent(Thing):
        pass

    class IntentSalutation(Intent):
        pass

    class IntentInformation(Intent):
        pass

    class IntentAction(Intent):
        pass

    class IntentSante(Intent):
        pass

    class IntentEmotion(Intent):
        pass

    class IntentInconnu(Intent):
        pass

    class a_pour_mots_cles(Intent >> str, FunctionalProperty):
        pass

    class a_pour_reponse(Intent >> str, FunctionalProperty):
        pass

    n1 = IntentSalutation("salutation")
    n1.a_pour_mots_cles = "bonjour,salut,bonsoir,allo,hey"
    n1.a_pour_reponse = "Bonjour ! Comment allez-vous ?"

    n2 = IntentInformation("info_heure")
    n2.a_pour_mots_cles = "heure,horloge,quelle heure"
    n2.a_pour_reponse = "HEURE_SYSTEME"

    n3 = IntentInformation("info_date")
    n3.a_pour_mots_cles = "date,jour,mois,calendrier"
    n3.a_pour_reponse = "DATE_SYSTEME"
    n5 = IntentAction("action_rappel")
    n5.a_pour_mots_cles = "rappel,alarme,medicament,pilule"
    n5.a_pour_reponse = "Pour quel moment ce rappel ?"

    n6 = IntentSante("sante_douleur")
    n6.a_pour_mots_cles = "douleur,mal,souffre,blesse,chute"
    n6.a_pour_reponse = "Je suis desole. Avez-vous besoin d aide? Mon programme offre des options basé sur la thérapie cognitivo-comportemental, si celà vous intéresse, dites: j'aurais besoin d'une session de thérapie."

    n7 = IntentEmotion("emotion_seul")
    n7.a_pour_mots_cles = "seul,solitude,triste,ennui"
    n7.a_pour_reponse = "Je suis la avec vous."

    n8 = IntentEmotion("emotion_bien")
    n8.a_pour_mots_cles = "bien,heureux,content,super"
    n8.a_pour_reponse = "Je suis heureux de vous entendre !"

    n9 = IntentInconnu("inconnu")
    n9.a_pour_mots_cles = ""
    n9.a_pour_reponse = "Pouvez-vous reformuler ?"

onto.save(file=ONTO_PATH, format="rdfxml")
print("Ontologie sauvegardee :", ONTO_PATH)
print("Termine.")
