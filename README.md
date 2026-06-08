# MVP Validador de Modelo IA

Este projeto e um MVP em Streamlit para testar um modelo treinado salvo em `.joblib`, `.pkl` ou `.pickle` usando um dataset enviado pelo usuario.

## O que o MVP faz

- Permite escolher um modelo treinado por upload ou caminho local.
- Reconhece modelos salvos diretamente ou dentro de um dicionario com chaves como `modelo`, `model` ou `pipeline`.
- Permite enviar dataset em CSV, Excel ou Parquet.
- Permite escolher a coluna alvo, as colunas de entrada e o tipo de avaliacao.
- Sorteia uma porcentagem do dataset para formar a reserva de teste.
- Sorteia de 1% a 100% dessa reserva para executar a verificacao.
- Usa amostragem aleatoria, nao registros sequenciais.
- Mostra mensagens de andamento ao iniciar a verificacao.
- Gera metricas de desempenho.
- Gera matriz de confusao, scatter plot, barras, linha, curva de aprendizado, ROC e Precision-Recall quando o tipo de modelo permite.
- Permite baixar a amostra selecionada e o resultado completo.

## O que foi acrescentado

- Escolha da semente aleatoria para repetir o mesmo sorteio quando necessario.
- Modo automatico de preparo de variaveis para preencher valores ausentes e codificar categorias simples se o modelo falhar com os dados originais.
- Suporte a classificacao e regressao.
- Modo sem coluna alvo para gerar apenas previsoes.
- Resumo do modelo carregado, incluindo variaveis esperadas e classes quando disponiveis.
- Avisos quando algum grafico nao puder ser calculado, por exemplo ROC sem probabilidades.
- Padronizacao automatica dos rotulos de classificacao para evitar erro quando o valor real esta como texto e a previsao esta como numero.
- Legendas explicando para quais tipos de modelo cada grafico e mais indicado e como interpretar o resultado.
- Grafico de linha de classificacao ajustado para mostrar evolucao da acuracia na amostra, evitando leitura errada de registros aleatorios como serie temporal.

## Como rodar

Abra um terminal dentro desta pasta e execute:

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Depois disso, o navegador abrira o MVP.

## Arquivos esperados

- Modelo: `modelo_preventivo_licencas.joblib` ou outro arquivo `.joblib/.pkl`.
- Dataset: arquivo `.csv`, `.xlsx`, `.xls` ou `.parquet`.

O dataset deve conter as mesmas variaveis usadas no treinamento do modelo. Para avaliar se o modelo esta bom, inclua tambem a coluna alvo com o valor real.

## Erro comum: dict object has no attribute predict

Esse erro acontece quando o arquivo `.joblib` nao contem diretamente um modelo, mas sim um dicionario com varias informacoes.

Exemplo comum:

```python
joblib.dump({
    "modelo": modelo_treinado,
    "colunas": colunas_do_treino,
    "metricas": metricas
}, "modelo_preventivo_licencas.joblib")
```

O app agora tenta encontrar automaticamente o modelo dentro desse dicionario.

## Erro comum: Mix of label input types

Esse erro acontece quando as classes reais e preditas chegam com tipos diferentes.

Exemplo:

- Valor real no dataset: `"1"` como texto.
- Valor predito pelo modelo: `1` como numero.

Para metricas de classificacao, o app agora normaliza esses rotulos internamente antes de calcular acuracia, matriz de confusao, ROC e Precision-Recall. Os valores originais continuam aparecendo na tabela de resultado.

## Interpretacao dos graficos

Nem todo grafico mede qualidade diretamente.

- Matriz de confusao, ROC, Precision-Recall, F1 e acuracia sao graficos/metricas fortes para classificacao.
- Scatter plot ajuda a enxergar separacao visual entre grupos, mas depende muito das variaveis escolhidas.
- Barras mostram distribuicao real x predita; ajudam a detectar vies, mas nao mostram acerto registro a registro.
- Linha de classificacao mostra a acuracia acumulada da amostra.
- Graficos de regressao so devem ser usados quando o alvo e numerico continuo.
