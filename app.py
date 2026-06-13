from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Configuração da página
# ---------------------------------------------------------
st.set_page_config(
    page_title="HotelGuard",
    page_icon="🏨",
    layout="wide",
)


# ---------------------------------------------------------
# Carregamento do modelo
# ---------------------------------------------------------
CAMINHO_MODELO = Path(__file__).parent / "hotelguard_modelo.joblib"

CAMINHO_RESULTADOS_VALIDACAO = (
    Path(__file__).parent / "resultados_validacao.csv"
)

CAMINHO_IMPORTANCIAS = (
    Path(__file__).parent / "importancias_variaveis.csv"
)



@st.cache_resource
def carregar_modelo():
    if not CAMINHO_MODELO.exists():
        raise FileNotFoundError(
            "O arquivo hotelguard_modelo.joblib não foi encontrado."
        )

    pacote = joblib.load(CAMINHO_MODELO)

    chaves_obrigatorias = {
        "modelo",
        "limiar",
        "colunas_numericas",
        "colunas_categoricas",
    }

    chaves_ausentes = chaves_obrigatorias - set(pacote.keys())

    if chaves_ausentes:
        raise KeyError(
            f"O pacote do modelo não possui as chaves: {chaves_ausentes}"
        )

    return pacote


try:
    pacote_modelo = carregar_modelo()

    modelo = pacote_modelo["modelo"]
    limiar = float(pacote_modelo["limiar"])
    colunas_numericas = pacote_modelo["colunas_numericas"]
    colunas_categoricas = pacote_modelo["colunas_categoricas"]

except Exception as erro:
    st.error(f"Não foi possível carregar o modelo: {erro}")
    st.stop()


# ---------------------------------------------------------
# Recuperar categorias aprendidas pelo One-Hot Encoder
# ---------------------------------------------------------
def obter_categorias():
    try:
        preprocessamento = modelo.named_steps["preprocessamento"]

        pipeline_categorico = (
            preprocessamento
            .named_transformers_["categoricas"]
        )

        one_hot = pipeline_categorico.named_steps["onehot"]

        return {
            coluna: list(categorias)
            for coluna, categorias in zip(
                colunas_categoricas,
                one_hot.categories_,
            )
        }

    except Exception as erro:
        st.error(
            "Não foi possível recuperar as categorias do modelo: "
            f"{erro}"
        )
        st.stop()


categorias = obter_categorias()

# ---------------------------------------------------------
# Carregamento dos relatórios do Colab
# ---------------------------------------------------------
@st.cache_data
def carregar_relatorios():
    relatorios = {}

    if CAMINHO_RESULTADOS_VALIDACAO.exists():
        relatorios["validacao"] = pd.read_csv(
            CAMINHO_RESULTADOS_VALIDACAO
        )

    if CAMINHO_IMPORTANCIAS.exists():
        relatorios["importancias"] = pd.read_csv(
            CAMINHO_IMPORTANCIAS
        )

    return relatorios


relatorios = carregar_relatorios()


# ---------------------------------------------------------
# Função de previsão
# ---------------------------------------------------------
def prever_cancelamento(dados_reserva):
    entrada = pd.DataFrame([dados_reserva])

    entrada = entrada[
        colunas_numericas + colunas_categoricas
    ]

    probabilidade = modelo.predict_proba(
        entrada
    )[:, 1][0]

    previsao = int(probabilidade >= limiar)

    if probabilidade < 0.35:
        nivel_risco = "Baixo"
        recomendacao = (
            "Acompanhamento normal da reserva."
        )

    elif probabilidade < limiar:
        nivel_risco = "Moderado"
        recomendacao = (
            "Considere enviar um lembrete ou solicitar "
            "uma confirmação ao cliente."
        )

    else:
        nivel_risco = "Alto"
        recomendacao = (
            "Recomenda-se realizar uma confirmação antecipada "
            "com o cliente."
        )

    return {
        "probabilidade": probabilidade,
        "previsao": previsao,
        "nivel_risco": nivel_risco,
        "recomendacao": recomendacao,
    }


# ---------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------
st.title("🏨 HotelGuard")

st.write(
    "Sistema inteligente de apoio à previsão de "
    "cancelamentos de reservas de hotéis."
)

st.caption(
    f"Limiar de decisão utilizado pelo modelo: {limiar:.2f}"
)

aba_previsao, aba_painel, aba_modelo = st.tabs(
    [
        "Prever cancelamento",
        "Painel gerencial",
        "Sobre o modelo",
    ]
)


# ---------------------------------------------------------
# Aba de previsão
# ---------------------------------------------------------
with aba_previsao:
    st.subheader("Dados da reserva")

    st.write(
        "Preencha as informações conhecidas no momento "
        "da reserva."
    )

    with st.form("formulario_reserva"):
        coluna_1, coluna_2, coluna_3 = st.columns(3)

        with coluna_1:
            hotel = st.selectbox(
                "Tipo de hotel",
                categorias["hotel"],
            )

            lead_time = st.number_input(
                "Antecedência da reserva, em dias",
                min_value=0,
                value=30,
                step=1,
            )

            arrival_date_month = st.selectbox(
                "Mês de chegada",
                categorias["arrival_date_month"],
            )

            stays_in_weekend_nights = st.number_input(
                "Diárias em fim de semana",
                min_value=0,
                value=1,
                step=1,
            )

            stays_in_week_nights = st.number_input(
                "Diárias durante a semana",
                min_value=0,
                value=2,
                step=1,
            )

            adr = st.number_input(
                "Preço médio da diária",
                min_value=0.0,
                value=100.0,
                step=1.0,
                format="%.2f",
            )

        with coluna_2:
            adults = st.number_input(
                "Adultos",
                min_value=1,
                value=2,
                step=1,
            )

            children = st.number_input(
                "Crianças",
                min_value=0,
                value=0,
                step=1,
            )

            babies = st.number_input(
                "Bebês",
                min_value=0,
                value=0,
                step=1,
            )

            meal = st.selectbox(
                "Tipo de refeição",
                categorias["meal"],
            )

            country = st.selectbox(
                "País de origem",
                categorias["country"],
                index=(
                    categorias["country"].index("PRT")
                    if "PRT" in categorias["country"]
                    else 0
                ),
            )

            customer_type = st.selectbox(
                "Tipo de cliente",
                categorias["customer_type"],
            )

        with coluna_3:
            market_segment = st.selectbox(
                "Segmento de mercado",
                categorias["market_segment"],
            )

            distribution_channel = st.selectbox(
                "Canal de distribuição",
                categorias["distribution_channel"],
            )

            reserved_room_type = st.selectbox(
                "Tipo de quarto reservado",
                categorias["reserved_room_type"],
            )

            deposit_type = st.selectbox(
                "Tipo de depósito",
                categorias["deposit_type"],
            )

            is_repeated_guest = st.selectbox(
                "Hóspede recorrente?",
                options=[0, 1],
                format_func=lambda valor: (
                    "Sim" if valor == 1 else "Não"
                ),
            )

            previous_cancellations = st.number_input(
                "Cancelamentos anteriores",
                min_value=0,
                value=0,
                step=1,
            )

        st.markdown("### Informações adicionais")

        coluna_4, coluna_5, coluna_6 = st.columns(3)

        with coluna_4:
            previous_bookings_not_canceled = st.number_input(
                "Reservas anteriores mantidas",
                min_value=0,
                value=0,
                step=1,
            )

        with coluna_5:
            required_car_parking_spaces = st.number_input(
                "Vagas de estacionamento solicitadas",
                min_value=0,
                value=0,
                step=1,
            )

        with coluna_6:
            total_of_special_requests = st.number_input(
                "Solicitações especiais",
                min_value=0,
                value=0,
                step=1,
            )

        botao_prever = st.form_submit_button(
            "Analisar reserva",
            use_container_width=True,
        )

    if botao_prever:
        dados_reserva = {
            "lead_time": lead_time,
            "stays_in_weekend_nights": stays_in_weekend_nights,
            "stays_in_week_nights": stays_in_week_nights,
            "adults": adults,
            "children": children,
            "babies": babies,
            "is_repeated_guest": is_repeated_guest,
            "previous_cancellations": previous_cancellations,
            "previous_bookings_not_canceled": (
                previous_bookings_not_canceled
            ),
            "adr": adr,
            "required_car_parking_spaces": (
                required_car_parking_spaces
            ),
            "total_of_special_requests": (
                total_of_special_requests
            ),
            "hotel": hotel,
            "arrival_date_month": arrival_date_month,
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "distribution_channel": distribution_channel,
            "reserved_room_type": reserved_room_type,
            "deposit_type": deposit_type,
            "customer_type": customer_type,
        }

        resultado = prever_cancelamento(
            dados_reserva
        )

        probabilidade_percentual = (
            resultado["probabilidade"] * 100
        )

        st.divider()
        st.subheader("Resultado da análise")

        metrica_1, metrica_2, metrica_3 = st.columns(3)

        with metrica_1:
            st.metric(
                "Probabilidade de cancelamento",
                f"{probabilidade_percentual:.2f}%",
            )

        with metrica_2:
            st.metric(
                "Nível de risco",
                resultado["nivel_risco"],
            )

        with metrica_3:
            st.metric(
                "Classificação",
                (
                    "Provável cancelamento"
                    if resultado["previsao"] == 1
                    else "Provável manutenção"
                ),
            )

        st.progress(
            min(
                max(resultado["probabilidade"], 0.0),
                1.0,
            )
        )

        if resultado["nivel_risco"] == "Alto":
            st.error(
                f"Recomendação: {resultado['recomendacao']}"
            )

        elif resultado["nivel_risco"] == "Moderado":
            st.warning(
                f"Recomendação: {resultado['recomendacao']}"
            )

        else:
            st.success(
                f"Recomendação: {resultado['recomendacao']}"
            )

        with st.expander(
            "Visualizar dados utilizados na previsão"
        ):
            st.dataframe(
                pd.DataFrame([dados_reserva]),
                use_container_width=True,
                hide_index=True,
            )

# ---------------------------------------------------------
# Aba do painel gerencial
# ---------------------------------------------------------
with aba_painel:
    st.subheader("Painel gerencial")

    st.write(
        "Resumo dos resultados do modelo e dos principais "
        "fatores considerados nas previsões."
    )

    # -----------------------------------------------------
    # Indicadores do modelo final
    # -----------------------------------------------------
    st.markdown("### Desempenho final do Random Forest")

    metricas_teste = pacote_modelo.get(
        "metricas_teste",
        {}
    )

    if metricas_teste:
        colunas_indicadores = st.columns(
            len(metricas_teste)
        )

        for coluna, (nome, valor) in zip(
            colunas_indicadores,
            metricas_teste.items(),
        ):
            coluna.metric(
                nome,
                f"{float(valor):.2%}",
            )

    else:
        st.warning(
            "As métricas finais não foram encontradas "
            "no arquivo do modelo."
        )

    st.caption(
        f"O sistema classifica uma reserva como provável "
        f"cancelamento quando a probabilidade é igual ou "
        f"superior a {limiar:.0%}."
    )

    st.divider()

    # -----------------------------------------------------
    # Comparação dos modelos
    # -----------------------------------------------------
    st.markdown("### Comparação dos modelos")

    if "validacao" in relatorios:
        resultados_validacao = (
            relatorios["validacao"].copy()
        )

        colunas_metricas = [
            "Acurácia",
            "Precisão",
            "Recall",
            "F1-score",
            "ROC-AUC",
        ]

        colunas_existentes = [
            coluna
            for coluna in colunas_metricas
            if coluna in resultados_validacao.columns
        ]

        st.bar_chart(
            resultados_validacao.set_index(
                "Modelo"
            )[colunas_existentes],
            height=420,
        )

        tabela_exibicao = (
            resultados_validacao.copy()
        )

        for coluna in colunas_existentes:
            tabela_exibicao[coluna] = (
                tabela_exibicao[coluna] * 100
            ).round(2)

        st.dataframe(
            tabela_exibicao,
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "O Random Forest foi selecionado por apresentar "
            "a melhor capacidade geral de separar reservas "
            "canceladas e mantidas."
        )

    else:
        st.warning(
            "O arquivo resultados_validacao.csv não foi "
            "encontrado na pasta da interface."
        )

    st.divider()

    # -----------------------------------------------------
    # Importância das variáveis
    # -----------------------------------------------------
    st.markdown("### Variáveis mais importantes")

    if "importancias" in relatorios:
        importancias = (
            relatorios["importancias"]
            .copy()
            .sort_values(
                "Importância",
                ascending=False,
            )
        )

        top_importancias = importancias.head(10)

        st.bar_chart(
            top_importancias.set_index(
                "Variável original"
            )["Importância"],
            height=450,
        )

        tabela_importancias = (
            top_importancias.copy()
        )

        tabela_importancias[
            "Importância"
        ] = (
            tabela_importancias[
                "Importância"
            ] * 100
        ).round(2)

        tabela_importancias = (
            tabela_importancias.rename(
                columns={
                    "Importância": "Importância (%)"
                }
            )
        )

        st.dataframe(
            tabela_importancias,
            use_container_width=True,
            hide_index=True,
        )

        st.warning(
            "A importância indica quanto o modelo utilizou "
            "cada variável. Ela não significa que a variável "
            "seja a causa do cancelamento."
        )

    else:
        st.warning(
            "O arquivo importancias_variaveis.csv não foi "
            "encontrado na pasta da interface."
        )

    st.divider()

    # -----------------------------------------------------
    # Orientações para o gestor
    # -----------------------------------------------------
    st.markdown("### Orientações de uso")

    st.markdown(
        """
        - **Risco baixo:** acompanhamento normal da reserva;
        - **Risco moderado:** envio de lembrete ou solicitação
          de confirmação;
        - **Risco alto:** contato antecipado com o cliente e
          acompanhamento mais próximo;
        - a previsão deve apoiar a decisão do gestor, e não
          substituir a análise profissional.
        """
    )

# ---------------------------------------------------------
# Aba sobre o modelo
# ---------------------------------------------------------
with aba_modelo:
    st.subheader("Informações do modelo")

    st.write(
        "O HotelGuard utiliza um modelo Random Forest "
        "treinado para identificar reservas com maior "
        "probabilidade de cancelamento."
    )

    st.markdown(
        """
        **Características principais**

        - Classificação binária;
        - Random Forest;
        - Limiar ajustado com conjunto de validação;
        - Variáveis numéricas e categóricas;
        - One-Hot Encoding para atributos categóricos;
        - Resultado apresentado como probabilidade e nível de risco.
        """
    )

    if "metricas_teste" in pacote_modelo:
        metricas = pacote_modelo["metricas_teste"]

        st.markdown("### Desempenho no conjunto de teste")

        colunas_metricas = st.columns(
            len(metricas)
        )

        for coluna, (nome, valor) in zip(
            colunas_metricas,
            metricas.items(),
        ):
            coluna.metric(
                nome,
                f"{valor:.2%}",
            )

    st.info(
        "O sistema oferece apoio à tomada de decisão. "
        "A previsão não representa uma garantia de que "
        "a reserva será ou não cancelada."
    )
