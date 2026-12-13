# Anna Balla — end-to-end transcripts (live Flask server)

Captured 2026-12-12 from the real app_flask.py server on http://localhost:5059 (GROQ_LLM_ENABLED=0, real data/clinical protocols, no clinician approvals). Each scenario uses a fresh cookie session. Consultation cards are abridged to: About you | Warning-sign check | C. Medicine safety | E. Prescription.

### 0. Reported sore-throat conversation (exact script)

**Patient:** My throat hurts.  
**Anna:** I understand. You mentioned throat discomfort (“my throat hurts”). Are you having difficulty swallowing, meaning food or drink won't go down or you can't swallow your saliva, rather than just pain when you swallow?

**Patient:** Yes, it hurts when I swallow food.  
**Anna:** I've added pain when swallowing (“it hurts when i swallow food”) to what you've told me. Thank you. Pain when swallowing is common with a sore throat, but it is different from difficulty swallowing, so I'd like to check. Just to make sure I understand: is swallowing only painful, or are you physically having difficulty swallowing, such as food or drink not going down or being unable to swallow your saliva?

**Patient:** No, I don't have any other difficulty swallowing or breathing.  
**Anna:** Thank you for clarifying. I've noted that swallowing is painful, but you are not having difficulty swallowing. I've also noted that you are not having trouble breathing. When did the throat discomfort and pain when swallowing start?

**Patient:** It started two days ago.  
**Anna:** I've noted that your throat discomfort and pain when swallowing started two days ago. Do you have any other symptoms, such as a fever or feeling hot and shivery, a cough, a runny nose, or swollen glands in your neck?

**Patient:** No other symptoms.  
**Anna:** Okay, none of those. Is your throat discomfort getting better, staying the same, or getting worse?

**Patient:** Staying the same.  
**Anna:** I've noted that your throat discomfort is about the same. How would you describe your throat discomfort — mild, moderate or severe?

**Patient:** Moderate.  
**Anna:** I've noted that your throat discomfort is moderate. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No cough.  
**Anna:** Yes, I've already noted that you don't have cough. Coming back to my earlier question. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** I haven't taken any medicine.  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** My allergies are unknown.  
**Anna:** That's okay. I'll record your allergy status as unknown, not as "no allergies", and point out where it matters. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies unknown (you were not sure) Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present difficulty breathing or noisy, high-pitched breathing difficulty swallowing (food or drink not going down, or being unable to swallow saliva) (confirmed after clarification) | C. Medicine safety Your allergy status is unknown, so it has not been treated as "no allergies". Tell the pharmacist about any reaction you have had to a medicine before you buy one. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 1. Male patient (abdominal pain) - pregnancy never asked

**Patient:** I'm a 40 year old man and I have stomach pain since yesterday  
**Anna:** I understand. You mentioned stomach pain that began yesterday. Thank you, I've noted your age as 40 years. Do you have either of these: blood in your vomit or stool, or being unable to keep fluids down?

**Patient:** No  
**Anna:** Okay, I've noted that you have none of these: blood in your vomit or stool or being unable to keep fluids down. How would you describe your stomach pain — mild, moderate or severe?

**Patient:** Moderate  
**Anna:** I've noted that your stomach pain is moderate. Where is the pain: upper stomach, lower stomach, one side, or all over?

**Patient:** All over  
**Anna:** Thank you, I've noted that. Do you also have vomiting, diarrhoea, a fever, or burning when you pass urine?

**Patient:** No  
**Anna:** Okay, none of those. Is your stomach pain getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your stomach pain is about the same. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age 40 years Sex (as you told me) male Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present blood in vomit or stool being unable to keep fluids down | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 2. Woman for whom pregnancy is not possible

**Patient:** I'm a 55 year old woman, I've been through the menopause. I have lower abdominal pain since this morning  
**Anna:** I understand. You mentioned stomach pain that began this morning. Thank you, I've noted your age as 55 years. Thank you, I've noted that pregnancy isn't possible for you. Do you have either of these: blood in your vomit or stool, or being unable to keep fluids down?

**Patient:** No  
**Anna:** Okay, I've noted that you have none of these: blood in your vomit or stool or being unable to keep fluids down. How would you describe your stomach pain — mild, moderate or severe?

**Patient:** Mild  
**Anna:** I've noted that your stomach pain is mild. Do you also have vomiting, diarrhoea, a fever, or burning when you pass urine?

**Patient:** No  
**Anna:** Okay, none of those. Is your stomach pain getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your stomach pain is about the same. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age 55 years Sex (as you told me) female Pregnancy not possible Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present blood in vomit or stool being unable to keep fluids down | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 3. Unknown pregnancy where clinically relevant

**Patient:** I'm a woman and I have lower tummy pain since yesterday  
**Anna:** I understand. You mentioned stomach pain that began yesterday. Do you have either of these: blood in your vomit or stool, or being unable to keep fluids down?

**Patient:** No  
**Anna:** Okay, I've noted that you have none of these: blood in your vomit or stool or being unable to keep fluids down. How would you describe your stomach pain — mild, moderate or severe?

**Patient:** Moderate  
**Anna:** I've noted that your stomach pain is moderate. Do you also have vomiting, diarrhoea, a fever, or burning when you pass urine?

**Patient:** No  
**Anna:** Okay, none of those. Is there any chance you could be pregnant? I ask because it changes which causes and treatments need to be considered.

**Patient:** I'm not sure  
**Anna:** Thank you. I'll treat pregnancy as possible, so I'll point out any medicine that needs care in pregnancy. Is your stomach pain getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your stomach pain is about the same. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Sex (as you told me) female Pregnancy unknown (you were not sure, so treated as possible) Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present blood in vomit or stool being unable to keep fluids down | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 4. Patient taking an existing medicine

**Patient:** I have a headache since this morning. I take warfarin every day.  
**Anna:** I understand. You mentioned headache that began this morning. I've noted that you take warfarin regularly. Do you have any of these: a stiff neck, confusion, or new weakness, numbness or trouble speaking?

**Patient:** No  
**Anna:** Okay, I've noted that you have none of these: a stiff neck, confusion or new weakness, numbness or trouble speaking. Did this headache come on suddenly and reach its worst within a minute or so, like a thunderclap?

**Patient:** No  
**Anna:** Okay, no sudden, very severe headache. Is your headache getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your headache is about the same. How would you describe your headache — mild, moderate or severe?

**Patient:** Moderate  
**Anna:** I've noted that your headache is moderate. Does light or noise make the headache worse, do you feel sick with it, or do you have a fever?

**Patient:** No  
**Anna:** Okay, none of those. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No allergies  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines warfarin | Warning-sign check Checked and not present confusion new weakness, numbness or trouble speaking a stiff neck a sudden, very severe headache that came on within a minute or so | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 5. Known allergy

**Patient:** I have a sore throat since yesterday and I'm allergic to ibuprofen  
**Anna:** I understand. You mentioned throat discomfort (“sore throat”) that began yesterday. I've noted your allergy to ibuprofen. Are you having difficulty swallowing, meaning food or drink won't go down or you can't swallow your saliva, rather than just pain when you swallow?

**Patient:** No  
**Anna:** Okay, no difficulty swallowing. Are you having any difficulty breathing, or a high-pitched noise when you breathe in?

**Patient:** No  
**Anna:** Okay, no trouble breathing. Do you have any other symptoms, such as a fever or feeling hot and shivery, a cough, a runny nose, or swollen glands in your neck?

**Patient:** No  
**Anna:** Okay, none of those. Is your throat discomfort getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your throat discomfort is about the same. How would you describe your throat discomfort — mild, moderate or severe?

**Patient:** Mild  
**Anna:** I've noted that your throat discomfort is mild. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies ibuprofen Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present difficulty breathing or noisy, high-pitched breathing difficulty swallowing (food or drink not going down, or being unable to swallow saliva) | C. Medicine safety Allergies you reported: ibuprofen. Medicines that conflict are marked Avoid. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 6. Unknown allergies

**Patient:** I have a headache since this morning  
**Anna:** I understand. You mentioned headache that began this morning. Do you have any of these: a stiff neck, confusion, or new weakness, numbness or trouble speaking?

**Patient:** No  
**Anna:** Okay, I've noted that you have none of these: a stiff neck, confusion or new weakness, numbness or trouble speaking. Did this headache come on suddenly and reach its worst within a minute or so, like a thunderclap?

**Patient:** No  
**Anna:** Okay, no sudden, very severe headache. Is your headache getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your headache is about the same. How would you describe your headache — mild, moderate or severe?

**Patient:** Mild  
**Anna:** I've noted that your headache is mild. Does light or noise make the headache worse, do you feel sick with it, or do you have a fever?

**Patient:** No  
**Anna:** Okay, none of those. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** I don't know  
**Anna:** That's okay. I'll record your allergy status as unknown, not as "no allergies", and point out where it matters. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies unknown (you were not sure) Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present confusion new weakness, numbness or trouble speaking a stiff neck a sudden, very severe headache that came on within a minute or so | C. Medicine safety Your allergy status is unknown, so it has not been treated as "no allergies". Tell the pharmacist about any reaction you have had to a medicine before you buy one. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.


### 7. Patient corrects a previous answer

**Patient:** I have a fever since yesterday  
**Anna:** I understand. You mentioned fever that began yesterday. Do you have either trouble breathing or chest pain?

**Patient:** Yes  
**Anna:** Thank you for telling me. Difficulty breathing needs emergency care. Please call your local emergency number now. Please don't wait to finish this consultation. If I misunderstood your answer, tell me and I'll update my notes. If you're under 18, tell a parent or guardian right away.

**Patient:** Sorry, I misunderstood. No, I don't have trouble breathing or chest pain.  
**Anna:** Thanks for correcting that. I've updated my notes: you are not having trouble breathing or chest pain, so I'm no longer treating it as a warning sign. If you do develop trouble breathing or chest pain, please get urgent medical help straight away. Have you noticed any other symptoms?

**Patient:** No  
**Anna:** Okay, thank you. Is your fever getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your fever is about the same. Have you measured your temperature, and if so, what was the highest reading?

**Patient:** No  
**Anna:** Okay. If you can, measure it with a thermometer; the reading helps a doctor judge how high the fever is. Are you able to drink fluids and pass urine normally?

**Patient:** Yes  
**Anna:** Thanks. Do you have a cough?

**Patient:** No  
**Anna:** Okay, no cough. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies not known Taken for this illness not known Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present chest pain difficulty breathing or noisy, high-pitched breathing Corrected by you (the latest answer is used) Warning-sign answer corrected: you first answered yes to "trouble breathing or chest pain", then told me you have none of these. | E. Prescription No prescription draft was prepared. Your symptoms don't match any condition in my clinical rules, so there is no treatment protocol to apply. Please see a doctor, who can examine you. A doctor can examine you and decide on treatment.

**Patient:** No  
**Anna:** If anything changes, or you notice any of the warning signs in your summary, please seek medical care promptly. You can also ask me about a medicine, or for your summary again.

**Patient:** No  
**Anna:** If anything changes, or you notice any of the warning signs in your summary, please seek medical care promptly. You can also ask me about a medicine, or for your summary again.


### 8. Genuine emergency warning sign

**Patient:** My throat is very sore since yesterday  
**Anna:** I understand. You mentioned throat discomfort that began yesterday. Are you having difficulty swallowing, meaning food or drink won't go down or you can't swallow your saliva, rather than just pain when you swallow?

**Patient:** Yes, I can't swallow my saliva and I'm drooling  
**Anna:** You mentioned being unable to swallow or drooling, and this needs urgent attention. Please call your local emergency number or seek emergency care now.

**Patient:** I'm not sure  
**Anna:** You mentioned being unable to swallow or drooling, and this needs urgent attention. Please call your local emergency number or seek emergency care now.

**Patient:** What should I take?  
**Anna:** You mentioned being unable to swallow or drooling, and this needs urgent attention. Please call your local emergency number or seek emergency care now.


### 9. Unclear answer kept unclear after one clarification

**Patient:** I have a sore throat since yesterday  
**Anna:** I understand. You mentioned throat discomfort (“sore throat”) that began yesterday. Are you having difficulty swallowing, meaning food or drink won't go down or you can't swallow your saliva, rather than just pain when you swallow?

**Patient:** I'm not sure  
**Anna:** Thanks. Just to make sure I understand: is swallowing only painful, or are you physically having difficulty swallowing, such as food or drink not going down or being unable to swallow your saliva?

**Patient:** Maybe  
**Anna:** I still can't be sure whether you have difficulty swallowing, so I'll record it as unclear rather than ruling it out. To be safe, please get medical help urgently if you do have difficulty swallowing, and a clinician should check this today. Are you having any difficulty breathing, or a high-pitched noise when you breathe in?

**Patient:** No  
**Anna:** Okay, no trouble breathing. Do you have any other symptoms, such as a fever or feeling hot and shivery, a cough, a runny nose, or swollen glands in your neck?

**Patient:** No  
**Anna:** Okay, none of those. Is your throat discomfort getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your throat discomfort is about the same. How would you describe your throat discomfort — mild, moderate or severe?

**Patient:** Mild  
**Anna:** I've noted that your throat discomfort is mild. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Could not be confirmed or ruled out difficulty swallowing (food or drink not going down, or being unable to swallow saliva) Checked and not present difficulty breathing or noisy, high-pitched breathing | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. A possible warning sign could not be confirmed or ruled out, so a clinician needs to assess you before any prescription. (difficulty swallowing) Your safety comes first: please get the urgent care described above.


### 10. Straightforward complaint, no prescription preparation

**Patient:** I have a blocked nose and sneezing since two days  
**Anna:** I understand. You mentioned blocked nose and sneezing that began two days ago. Is there anything else you'd like to tell me about your symptoms before I ask a few questions?

**Patient:** No  
**Anna:** Okay, thank you. Are you having any difficulty breathing, or a high-pitched noise when you breathe in?

**Patient:** No  
**Anna:** Okay, no trouble breathing. Is your blocked nose getting better, staying the same, or getting worse?

**Patient:** Same  
**Anna:** I've noted that your blocked nose is about the same. Before I share treatment information, I need to check a couple of things for your safety. Have you taken any medicine for these symptoms so far, and if so, which one and when?

**Patient:** No  
**Anna:** Okay, no medicine taken for this so far. Do you have any allergies to medicines or anything else?

**Patient:** No allergies  
**Anna:** Okay, no known allergies. Thank you, I have everything I need. Here is my assessment and care plan. [CONSULTATION CARD] About you Age not asked (not needed for this advice) Allergies no known allergies Taken for this illness nothing yet Long-term conditions not known Regular medicines not known | Warning-sign check Checked and not present difficulty breathing or noisy, high-pitched breathing | C. Medicine safety You reported no known allergies. You have not taken any medicine for this yet. Many cold, flu and pain products contain paracetamol or ibuprofen, so check labels to avoid a double dose, and follow the package leaflet or a pharmacist's advice. | E. Prescription No prescription draft was prepared. No qualified clinician has authorized a treatment protocol for this situation, so I can't give a dose, frequency, timing or duration. A doctor or pharmacist needs to decide these for you. This does not mean you need a prescription. For most situations like this the self-care and pharmacy information above is the usual management; a doctor or pharmacist can advise on doses.

