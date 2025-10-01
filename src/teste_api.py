import pandas as pd
from analise_estatistica_api import AnaliseEstatisticaAPI

def main():
    df = pd.read_csv("exemplo.csv")
    api = AnaliseEstatisticaAPI(df)

    print("Tipos nas colunas:")
    print(api.identificar_tipos())

    print("\nEstatísticas descritivas:")
    print(api.estatisticas_descritivas())

    print("\nDetecção de outliers (coluna salario):")
    outliers = api.detectar_outliers_iqr("salario")
    print(outliers)

    print("\nFrequências categóricas (coluna sexo):")
    print(api.frequencias_categoricas("sexo"))

if __name__ == "__main__":
    main()
