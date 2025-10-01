import streamlit as st
import pandas as pd
import os
import re
import uuid
import numpy as np
import codecs

# Importa os componentes para usar a API do Google Gemini
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage
from langchain_experimental.tools import PythonREPLTool
import google.generativeai as genai

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, Annotated, List
import operator

# --- 1. Estado da Aplicação (LangGraph) ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    dataframe_head: str
    generated_code: str
    agent_outcome: str
    next_node: str
    error_count: int

# --- 2. Lógica dos Agentes ---

def get_llm():
    """Inicializa e retorna o Modelo de Chat configurado para a API do Gemini."""
    if not st.session_state.get("google_api_key"):
        st.error("Chave da API do Google não fornecida. Por favor, insira-a na barra lateral.")
        st.stop()

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=st.session_state.google_api_key,
        temperature=0.0,
        convert_system_message_to_human=True
    )

# --- Nós do Grafo (LangGraph) ---

def router_node(state: AgentState):
    """Agente Roteador: Classifica a pergunta com base em regras e exemplos aprimorados."""
    messages = state['messages']
    prompt = f"""Você é um agente roteador especialista. Sua tarefa é classificar a pergunta do usuário em uma de duas categorias: 'data_scientist' ou 'analyst'.

**REGRAS DE CLASSIFICAÇÃO:**

1.  **Use 'data_scientist' para qualquer pergunta que requeira:**
    * Cálculos (média, soma, contagem, etc.).
    * Busca de informações específicas nos dados (qual o maior valor, filtre as linhas, etc.).
    * Geração de qualquer tipo de gráfico ou visualização.
    * Perguntas que contenham palavras-chave como: "qual é", "quantas", "calcule", "mostre", "crie", "gere", "filtre", "compare", "tabela".

2.  **Use 'analyst' para:**
    * Saudações, despedidas ou conversas gerais (ex: "olá", "obrigado").
    * Perguntas que pedem um resumo ou conclusões sobre análises já realizadas no histórico da conversa (ex: "faça um resumo do que vimos", "qual a sua conclusão?").

**EXEMPLOS:**
- Pergunta: "qual a média de idade?" -> Classificação: data_scientist
- Pergunta: "crie um gráfico de barras das vendas por categoria" -> Classificação: data_scientist
- Pergunta: "obrigado pela ajuda" -> Classificação: analyst
- Pergunta: "e qual a conclusão que tiramos disso?" -> Classificação: analyst
- Pergunta: "mostre as 5 primeiras linhas numa tabela" -> Classificação: data_scientist

Classifique a seguinte pergunta do usuário:
Pergunta: "{messages[-1].content}"
Classificação:"""

    llm = get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])
    
    classification = response.content.strip().lower().replace('\\', '')

    print(f"--- Roteador classificou como: {classification} ---")
    if "data_scientist" in classification:
        return {"next_node": "data_scientist"}
    else:
        return {"next_node": "analyst"}

def decide_next_node(state: AgentState):
    """Lê a decisão do estado e direciona para o próximo nó."""
    return state["next_node"]

def data_scientist_node(state: AgentState):
    """
    Agente Cientista de Dados: Gera ou corrige o código Python.
    """
    print("--- Entrando no Nó Cientista de Dados ---")
    
    prompt_messages = []
    
    if state.get("error_count", 0) > 0:
        error_context = f"""
**ERRO NA EXECUÇÃO ANTERIOR:**
O código que você gerou anteriormente falhou com o seguinte erro:
---
{state['agent_outcome']}
---
Por favor, analise o erro, corrija o código anterior e gere uma nova versão completa que resolva o problema.
"""
        prompt_messages.append(HumanMessage(content=error_context))

    system_prompt = f"""Você é uma ferramenta de tradução de linguagem natural para código Python. Sua única tarefa é converter a pergunta do usuário em um único bloco de código Python para analisar um DataFrame pandas chamado 'df'.

**CONTEXTO:**
- O cabeçalho do `df` é:
{state['dataframe_head']}

**REGRAS ABSOLUTAS:**
1.  **NÃO converse.** Sua resposta deve conter **APENAS e SOMENTE** o bloco de código Python.
2.  O código deve ser formatado com ```python ... ```.
3.  O código DEVE usar `print()` para produzir a saída de texto ou tabelas.
4.  **PARA TABELAS:** A sua saída DEVE ser `print(resultado_df.to_markdown())`. Esta é a única forma de mostrar uma tabela.
5.  **PARA GRÁFICOS:** Salve o gráfico em um arquivo (ex: `plot.png`) e sua **ÚLTIMA LINHA DE CÓDIGO** deve ser `print("Gráfico salvo em plot.png")`.
6.  **Verifique a sintaxe das funções pandas** para garantir que os parâmetros estão corretos.

**EXEMPLOS APRIMORADOS:**
- Pergunta: "qual o total de linhas?" -> ```python\nprint(len(df))\n```
- Pergunta: "conte os valores da coluna 'status'" -> ```python\nprint(df['status'].value_counts().to_markdown())\n```
- Pergunta: "mostre as linhas onde a idade é maior que 40" -> ```python\nprint(df[df['idade'] > 40].to_markdown())\n```
- Pergunta: "calcule a média de salário por departamento" -> ```python\nprint(df.groupby('departamento')['salario'].mean().to_markdown())\n```

Traduza a seguinte pergunta para código, seguindo estas regras estritamente.
"""
    prompt_messages.append(HumanMessage(content=system_prompt))
    prompt_messages.append(HumanMessage(content=state['messages'][-1].content))

    llm = get_llm()
    response = llm.invoke(prompt_messages)
    
    code_block = re.search(r"```python\n(.*)```", response.content, re.DOTALL)
    if code_block:
        code = code_block.group(1).strip()
    else:
        code = response.content.strip()

    print(f"--- Código Gerado (Tentativa {state.get('error_count', 0) + 1}):\n{code} ---")
    return {"generated_code": code}

def code_executor_node(state: AgentState):
    """
    Nó Executor: Executa o código, inspeciona o resultado para erros e atualiza o estado.
    """
    temp_csv_path = f"temp_df_{st.session_state.thread_id}.csv"
    
    if 'df' not in st.session_state or st.session_state.df is None:
        result_str = "Erro: O DataFrame não foi encontrado. Por favor, carregue um arquivo CSV."
        return {"agent_outcome": result_str, "error_count": state.get("error_count", 0) + 1}
        
    st.session_state.df.to_csv(temp_csv_path, index=False)
    
    code = state["generated_code"]
    
    code_prefix = f"import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\ndf = pd.read_csv('{temp_csv_path}')\n"
    full_code = code_prefix + code
    
    python_repl = PythonREPLTool()
    try:
        result_str = str(python_repl.run(full_code))
        
        is_error = "traceback" in result_str.lower() or "error" in result_str.lower()

        if is_error:
            print(f"--- Resultado da Execução (Falha Detectada):\n{result_str} ---")
            return {"agent_outcome": result_str, "error_count": state.get("error_count", 0) + 1}
        else:
            print(f"--- Resultado da Execução (Sucesso):\n{result_str} ---")
            return {"agent_outcome": result_str, "error_count": 0}

    except Exception as e:
        result_str = f"Erro crítico na ferramenta de execução de código: {e}"
        print(f"--- Resultado da Execução (Falha Crítica):\n{result_str} ---")
        return {"agent_outcome": result_str, "error_count": state.get("error_count", 0) + 1}
    finally:
        if os.path.exists(temp_csv_path):
            os.remove(temp_csv_path)

def decide_after_execution(state: AgentState):
    """Decide se deve tentar corrigir o código ou ir para o analista."""
    error_count = state.get("error_count", 0)
    if error_count > 0 and error_count < 2:
        print("--- Erro no Python detectado. Enviando para o agente debugar o código... ---")
        return "data_scientist"
    print("--- Execução finalizada. Indo para o analista. ---")
    return "analyst"

def analyst_node(state: AgentState):
    """Agente Analista: Limpa a saída, interpreta resultados, mas passa tabelas e gráficos diretamente."""
    print("--- Entrando no Nó Analista ---")
    raw_outcome = state.get('agent_outcome', '').strip()

    try:
        if (raw_outcome.startswith("'") and raw_outcome.endswith("'")) or \
           (raw_outcome.startswith('"') and raw_outcome.endswith('"')):
            raw_outcome = raw_outcome[1:-1]
        
        outcome = codecs.decode(raw_outcome, 'unicode_escape')
    except Exception:
        outcome = raw_outcome

    graph_match = re.search(r"Gráfico salvo em .*\.png", outcome, re.IGNORECASE)
    is_markdown_table = "|---|" in outcome

    if (graph_match and outcome.strip() == graph_match.group(0)) or is_markdown_table:
        print("--- Nó Analista: Gráfico ou Tabela detectado, pulando LLM. ---")
        return {"messages": [AIMessage(content=outcome)]}

    if outcome:
        if "error" in outcome.lower() or state.get("error_count", 0) > 0:
             input_text = f"""Você é um assistente de IA. A análise de dados falhou. Informe o usuário de forma clara sobre o erro final.
             Mensagem de erro final: --- {outcome} ---
             Explique o problema em português e sugira reformular a pergunta. Seja breve."""
        else:
            input_text = f"""Você é um analista de dados. Sua tarefa é interpretar o resultado da análise a seguir.

**REGRA MAIS IMPORTANTE:** Se o 'Resultado bruto' for uma tabela formatada em Markdown (contendo '|---|'), sua resposta deve ser **APENAS e SOMENTE** a tabela original. Não adicione nenhuma interpretação ou texto extra.

Para todos os outros casos, interprete o resultado de forma concisa e direta, respondendo em no máximo 3 frases.

Resultado bruto da análise:
---
{outcome}
---

Sua resposta em português:"""
    else:
        input_text = f"""Você é um assistente de IA amigável e se comunica em português. Responda à última pergunta do usuário com base **estritamente no histórico da conversa**. Não use conhecimento externo. **Seja breve.**
        Histórico da Conversa: {state['messages']}
        Última Pergunta: "{state['messages'][-1].content}"
        Sua resposta em português:"""

    print("--- Nó Analista: Chamando LLM para interpretação... ---")
    llm = get_llm()
    response_message = llm.invoke([HumanMessage(content=input_text)])
    interpreted_text = response_message.content
    print("--- Nó Analista: LLM respondeu. ---")
    
    if graph_match and graph_match.group(0) not in interpreted_text:
        interpreted_text += f"\n\n{graph_match.group(0)}"
        
    return {"messages": [AIMessage(content=interpreted_text)]}

# --- Interface Web (Streamlit) ---
def main():
    st.set_page_config(layout="wide", page_title="Analisador Multiagente com Gemini")
    st.title("🤖 Analisador de CSV com Sistema Multiagente utilizando Gemini Flash - por Adilson Rocha")

    if "app" not in st.session_state:
        memory = InMemorySaver()
        workflow = StateGraph(AgentState)
        workflow.add_node("router", router_node)
        workflow.add_node("data_scientist", data_scientist_node)
        workflow.add_node("code_executor", code_executor_node)
        workflow.add_node("analyst", analyst_node)
        workflow.set_entry_point("router")
        workflow.add_conditional_edges("router", decide_next_node, {"data_scientist": "data_scientist", "analyst": "analyst"})
        workflow.add_edge("data_scientist", "code_executor")
        workflow.add_conditional_edges("code_executor", decide_after_execution, {"data_scientist": "data_scientist", "analyst": "analyst"})
        workflow.add_edge("analyst", END)
        st.session_state.app = workflow.compile(checkpointer=memory)

    if "thread_id" not in st.session_state: st.session_state.thread_id = str(uuid.uuid4())
    if 'df' not in st.session_state: st.session_state.df = None
    if "current_file_details" not in st.session_state: st.session_state.current_file_details = None
    
    st.sidebar.title("Configuração")
    st.sidebar.text_input(
        "Insira sua Google API Key",
        type="password",
        key="google_api_key"
    )
    
    if st.session_state.get("google_api_key"):
        st.sidebar.markdown("---")
        st.sidebar.title("Carregar Dados")
        upload = st.sidebar.file_uploader("Escolha um arquivo CSV", type=["csv"])

        if upload is not None:
            file_details = (upload.name, upload.size)
            if st.session_state.current_file_details != file_details:
                with st.spinner("Processando arquivo..."):
                    try:
                        st.session_state.df = pd.read_csv(upload)
                        st.session_state.current_file_details = file_details
                        st.session_state.thread_id = str(uuid.uuid4())
                        st.sidebar.success(f"Arquivo '{upload.name}' carregado!")
                    except Exception as e:
                        st.sidebar.error(f"Erro ao ler o arquivo: {e}")
                        st.session_state.df = None
                        st.session_state.current_file_details = None
        
        if st.session_state.df is not None:
            st.sidebar.markdown("### Amostra dos Dados")
            st.sidebar.dataframe(st.session_state.df.head())

        app = st.session_state.app
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        history_state = app.get_state(config)
        history = history_state.values.get("messages", []) if history_state else []

        for msg in history:
            st.chat_message(msg.type).write(msg.content)
            match = re.search(r"Gráfico salvo em (.*\.(?:png|jpg|jpeg))", msg.content, re.IGNORECASE)
            if match and os.path.exists(match.group(1)):
                st.chat_message("ai").image(match.group(1))

        if st.session_state.df is not None:
            if prompt := st.chat_input("Faça uma pergunta sobre seus dados..."):
                st.chat_message("human").write(prompt)

                with st.spinner("Os agentes estão trabalhando..."):
                    initial_state = {
                        "messages": [HumanMessage(content=prompt)],
                        "dataframe_head": str(st.session_state.df.head().to_markdown()),
                        "error_count": 0
                    }
                    final_config = {**config, "recursion_limit": 15}
                    for event in app.stream(initial_state, final_config):
                        pass
                    st.rerun()
        else:
            st.info("Por favor, carregue um arquivo CSV na barra lateral para começar a análise.")
    else:
        st.info("Por favor, insira sua Google API Key na barra lateral para habilitar o analisador.")

if __name__ == "__main__":
    main()

