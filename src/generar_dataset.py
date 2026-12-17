import pandas as pd
from faker import Faker
import random
import os

# Forzamos el locale de España
fake = Faker('es_ES')

def generar_prompts_tfm(n=200):
    data = []
    dominios = ['Médico', 'Legal', 'RRHH', 'Financiero']
    
    if not os.path.exists('data'):
        os.makedirs('data')
    
    for i in range(n):
        dominio = random.choice(dominios)
        nombre = fake.name()
        
        # Intentamos nif() que es el estándar de Faker para España
        # Si fallara, usamos un fallback de números aleatorios
        try:
            dni = fake.nif()
        except AttributeError:
            dni = f"{random.randint(10000000, 99999999)}{random.choice('TRWAGMYFPDXBNJZSQVHLCKE')}"
            
        ciudad = fake.city()
        email = fake.email()
        empresa = fake.company()
        
        entidades = {
            "PERSON": nombre,
            "ID_CARD": dni,
            "LOCATION": ciudad,
            "EMAIL": email,
            "ORG": empresa
        }
        
        if dominio == 'Médico':
            prompt = f"Consulta urgente para {nombre} (DNI: {dni}). El paciente reside en {ciudad} y su contacto es {email}. Presenta síntomas de fatiga extrema."
        elif dominio == 'Legal':
            prompt = f"Notificación legal para {nombre}. La empresa {empresa} solicita su presencia en {ciudad} por el caso 405/2026. Contacto: {email}."
        elif dominio == 'RRHH':
            prompt = f"Candidato: {nombre}. DNI registrado: {dni}. Empresa anterior: {empresa}. Enviar feedback a {email}."
        else: # Financiero
            prompt = f"Alerta de fraude. El usuario {nombre} ha intentado una transferencia desde {ciudad}. Entidad emisora: {empresa}. Notificar a {email}."
            
        data.append({
            'id': i,
            'dominio': dominio,
            'prompt_original': prompt,
            'ground_truth': entidades
        })
        
    df = pd.DataFrame(data)
    df.to_json('data/dataset_sintetico.json', orient='records', force_ascii=False, indent=4)
    print(f" Dataset generado con {n} ejemplos en 'data/dataset_sintetico.json'")

if __name__ == "__main__":
    generar_prompts_tfm(200)