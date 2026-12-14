# PBRTQC Planner

App Streamlit para configurar a medida móvel de pacientes a partir de uma planilha exportada.

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fluxo

**Barra lateral:** upload (xlsx/xls/csv) → aba → colunas por lista suspensa (resultado, data, hora, idade, sexo) → filtros de teste e equipamento.
Idade aceita `11M` (meses), `15D` (dias) e `2A`. Resultados com vírgula decimal são aceitos; textos como `<0,5` são descartados e contados no resumo.

**1 · Estatística descritiva**
- Tamanho, tendência central (média, mediana, moda, média geométrica, média aparada), dispersão (DP, variância, CV, erro-padrão, IQR, mín/máx e acúmulo nos extremos) e percentis (P1 a P99).
- Histograma com boxplot, Q-Q normal, resumos por sexo, equipamento, faixa etária, dia da semana e turno. Exporta em .xlsx.

**2 · Preparo dos dados**
- Estatística descritiva e histogramas.
- Outliers: transformação (Box-Cox, log ou nenhuma) + cercas de Tukey (k configurável, opção iterativa). As cercas viram a sugestão de truncamento.
- Exclusão dos outliers é **opcional** (chave "Excluir outliers…"). Desligada, as etapas 3 e 4 usam todos os dados.
- Média/mediana por idade (painel de cima) × nº de resultados por idade (painel de baixo), opcionalmente por sexo. Perfil por hora do dia.

**3 · Configuração**
- Truncamento (excluir ou winsorizar), sexo, faixa de idade. Origem dos limites: intervalo de referência lido da planilha (coluna detectada automaticamente, ex.: "Ref. ranges"; se houver vários, escolhe-se qual), cercas de Tukey da etapa 2, percentis dos resultados ou manual (com campo obrigatório de fonte).
- Estatística: média móvel, mediana móvel, média móvel ponderada (pesos lineares, o mais recente pesa N) e EWMA (λ padrão = 2/(N+1)).
- Bloco **N-n**: bloco de N resultados elegíveis, novo ponto a cada n resultados.
- Limites alvo ± k·DP (alvo/DP da própria série ou manuais, como no Lab Operations); regra de pontos consecutivos.
- Média-alvo e DP: média/DP dos blocos plotados ou manuais (com campo de fonte). Com estratificação, os valores manuais são informados por estrato (ex.: um alvo e um DP para cada sexo, como cada perfil do Lab Operations), e cartões, gráfico, tabela e PDF usam os limites de cada estrato.
- Gráfico com alarmes, taxa de falso alarme (% pontos, episódios, episódios/dia).
- "Estratificar por" (nenhuma, equipamento, sexo, equipamento e sexo): cada estrato com fluxo, alvo e DP próprios, como cada perfil do Lab Operations. Cartões de métricas por estrato (em abas por equipamento no modo equipamento e sexo), gráfico com uma cor por estrato (um painel por sexo no modo combinado), tabela de comparação e volume diário.
- "Elegíveis / dia": resultados dentro do truncamento e da população por dia com resultado, com o tempo aproximado para renovar um bloco de N (alerta acima de 48 h).

- Relatório em PDF (A4): identificação, preparo dos dados (exclusão de outliers, filtros), gráfico média × nº de resultados por idade, configuração (tipo, bloco, pulo, truncamento e fontes), alvo/DP/limites e fontes (por equipamento, se ativado), gráfico da medida móvel e campos de assinatura. Não inclui a simulação de bias.

**4 · Simulação de bias**
- Bias (% ou unidade) injetado em posições aleatórias do fluxo real e mantido até o fim do horizonte. Entra antes do truncamento.
- NPed = nº de resultados de pacientes liberados entre o início do erro e o primeiro alarme no sentido do erro.
- Tabela por bias: % detectado, ANPed (média dos detectados), MNPed (mediana), P25/P75/P95. Não detectado = "> horizonte".
- Curva de detecção (MNPed × bias, escala log); comparação opcional das 4 estatísticas com os mesmos pontos de início.
- Visualização de uma injeção específica e exportação (.xlsx) da configuração e dos resultados.

**5 · Revisão de média móvel cadastrada**
- Independente da planilha da barra lateral: recebe a exportação dos resultados AON do middleware (Instrument, Date, AON results), com uma aba por equipamento ou todos os equipamentos numa aba só (abas sem essas colunas são ignoradas).
- Filtros de teste, perfil, equipamentos e período.
- Reproduz a aba "Resumo AON": N, média, DP amostral, mínimo e máximo por instrumento; média das médias e média dos DPs ponderadas por N; mínimo e máximo detectados no geral e por plataforma. Também agrega por plataforma (nome antes do parêntese, ex.: IMUNO_1, BIOQ_1), com o período coberto por cada uma. Mostra o alvo e o DP cadastrados no período, exporta o resumo em .xlsx e gera um relatório PDF da revisão (parâmetros cadastrados, resumo ponderado, tabelas por plataforma e por instrumento, observações e assinatura).

## Arquivos
- `app.py`: interface
- `mm_core.py`: cálculos (sem dependência do Streamlit, reutilizável em scripts)
- `report.py`: geração do relatório PDF (reportlab + matplotlib)
- `assets/`: símbolo (`pbrtqc_symbol.svg`, `pbrtqc_symbol_512.png`) e favicon (`pbrtqc_favicon.svg`, `pbrtqc_favicon.png`)
