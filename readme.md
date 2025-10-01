# Analisador CSV - Projeto Fase 1

Este projeto tem como objetivo desenvolver uma ferramenta para análise exploratória de dados (EDA) de arquivos CSV, utilizando Python, multiagentes e Streamlit para interface web.

## Estrutura do Projeto


/AnalisadorCSV  
├── /src  
│ ├── analise_estatistica_api.py  
│ ├── agente_multi.py  
│ └── interface_streamlit.py  
├── /notebooks  
│ └── exploratory_tests.ipynb  
├── requirements.txt  
├── README.md  
└── .gitignore  

## Tecnologias Utilizadas

- Python 3.13
- Pandas, NumPy, Matplotlib, Seaborn
- Streamlit para interface web
- Langchain para orquestração multiagente
- Ambiente virtual gerenciado via venv

## Como Configurar o Ambiente

1. Clonar o projeto
2. Criar e ativar ambiente virtual Python:

python -m venv .venv
source .venv/bin/activate # macOS/Linux
.venv\Scripts\activate # Windows PowerShell

3. Instalar dependências:

pip install -r requirements.txt


## Como Rodar o Projeto

- Para rodar interface Streamlit:

streamlit run src/interface_streamlit.py


## Contato

Para dúvidas ou contribuições, entre em contato pelo e-mail: adilson.rocha@hotmail.com
