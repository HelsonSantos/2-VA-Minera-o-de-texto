# Replicação: Avaliação Automática de Redações do Enem

Replicação do artigo **"Avaliação Automática de Redações do Enem: Um Estudo Empírico sobre Representações Linguísticas e Contextuais"** (Matos e Feltrim, PROPOR 2026), com uma extensão que faz o ajuste fino do BERTimbau.

Trabalho da disciplina de Mineração de Texto (UFRPE/UABJ, 2026.2), feito por Helson Gonçalves dos Santos Filho, Joana Beatriz da Silva Brandão e Lawrence Lopes Gomes Silva.

- Artigo original: Matos, G. G. de; Feltrim, V. D. PROPOR 2026, Vol. 1, p. 488–497.
- Código de referência dos autores: [GGMmattos/AES-ENEM-HybridModel](https://github.com/GGMmattos/AES-ENEM-HybridModel)

## O que o repositório contém

O estudo original prevê as notas das cinco competências do Enem com quatro representações do texto, usadas sozinhas ou combinadas:

| Representação | Como é obtida | Dimensão |
|---|---|---|
| TF-IDF | Uni e bigramas, 1.000 termos por competência (teste F), união das listas | 3.482 |
| NILC-Metrix | Versão pública rodada localmente via Docker | 152 |
| Tarefa-específicas | 27 indicadores de Neves (2025), do repositório do autor | 27 |
| Embedding | BERTimbau Base com pesos fixos, janelas de 512 tokens com sobreposição de 256, média dos [CLS] | 768 |

Todas as representações alimentam a mesma rede, uma MLP 256 → 128 → 64 com camada de saída CORAL (regressão ordinal), treinada separadamente para cada competência. A métrica é o Quadratic Weighted Kappa (QWK).

O notebook faz três coisas:

1. **Replicação:** as 15 combinações das quatro representações × 5 competências × 5 sementes, totalizando 375 modelos.
2. **Extensão:** ajuste fino do BERTimbau junto com a cabeça MLP + CORAL (3 sementes × 5 competências), isolado e combinado com os indicadores de Neves.
3. **Análise estatística:** intervalos de confiança de 95% por bootstrap (2.000 reamostras de textos), comparações pareadas entre modelos e matrizes de confusão por competência.

## Estrutura

```
.
├── README.md
├── Replicacao_AAR_Enem.ipynb   # notebook com todo o pipeline (Google Colab)
└── nilc_metrix.csv             # métricas do NILC-Metrix extraídas localmente
```

Os demais dados são baixados pelo próprio notebook.

## Dados

- **Corpus:** Enem-AES ([kamel-usp/aes_enem_dataset](https://huggingface.co/datasets/kamel-usp/aes_enem_dataset)), configuração `sourceAWithGraders`. O notebook baixa automaticamente pelo Hugging Face. São 395 redações e 1.165 avaliações, com até três notas por texto (a da plataforma e as de dois anotadores). As partições oficiais têm 758 avaliações de treino, 198 de validação e 209 de teste.
- **Indicadores de Neves:** baixados automaticamente de [MuriloLCN/aes-enem](https://github.com/MuriloLCN/aes-enem) (`indicadores_atualizados.csv`).
- **NILC-Metrix:** os autores do artigo não disponibilizaram essas métricas. O arquivo `nilc_metrix.csv` foi gerado por nós com a versão pública do NILC-Metrix, executada localmente em um contêiner Docker sobre os textos do corpus. Ela não inclui o parser PALAVRAS, que exige licença, e por isso calcula 152 das 200 métricas (de `adjective_ratio` a `ratio_function_to_content_words`). Esse é o mesmo intervalo de colunas usado no código original. O CSV tem uma linha por avaliação do corpus, com as colunas `split`, `pos`, `id_prompt`, `id` e `reference` seguidas das métricas.

## Como executar

1. Abra `Replicacao_AAR_Enem.ipynb` no Google Colab.
2. Em *Ambiente de execução → Alterar o tipo de ambiente de execução*, escolha **GPU T4**.
3. Envie o `nilc_metrix.csv` deste repositório para a raiz da sessão (`/content`), arrastando o arquivo para o painel de arquivos. Se esquecer, a célula de configuração abre o seletor de upload.
4. Rode *Ambiente de execução → Executar tudo*.

Dependências: o Colab já traz PyTorch, Transformers, scikit-learn, pandas e NLTK. A única instalação extra é feita pelo próprio notebook (`pip install coral-pytorch`).

Tempo aproximado numa T4:

| Etapa | Tempo |
|---|---|
| Extração dos embeddings do BERTimbau | alguns minutos (primeira execução) |
| Replicação, 375 modelos | cerca de 8 minutos |
| Extensão, 15 ajustes finos | cerca de 14 minutos |

Os resultados ficam em `/content`, que é apagado quando a sessão reinicia. Para guardar entre sessões, troque `RESULTADOS_CSV` e `FT_RESULTADOS_CSV` por caminhos no Google Drive. Se o CSV já existir, o notebook pula os testes que já foram feitos.

## Seções do notebook

| Seção | Conteúdo |
|---|---|
| 0 | Instalação e configuração (caminhos, GPU) |
| 1 | `CorpusEnemAES`: carrega o corpus e o subconjunto não divergente |
| 2 | `RepresentacaoTFIDF` |
| 3 | `CodificadorBERTimbau` |
| 4 | `CarregadorNILCMetrix` |
| 5 | `IndicadoresNeves` |
| 6 | `ConjuntoRepresentacoes`: concatenação, imputação e z-score ajustado no treino |
| 7 | `MLPCoral` e `ClassificadorOrdinalCoral` |
| 8 | Avaliação (QWK no teste completo e no subconjunto não divergente) |
| 9–10 | Preparação e exemplo de como montar um teste |
| 11–12 | Todos os testes da replicação e resumo comparado com o artigo |
| 13 | Extensão: ajuste fino do BERTimbau |
| 14 | Intervalos de confiança por bootstrap |
| 15 | Análise de erros (matrizes de confusão) |
| 16 | Conclusão da extensão |

## Principais resultados

QWK médio das cinco competências no teste completo (média ± desvio padrão entre sementes):

| Modelo | Artigo | Replicação |
|---|---|---|
| Embedding | 0,40 | 0,458 ± 0,018 |
| Embedding + Tarefa-específicas | 0,42 | 0,453 ± 0,016 |
| Tarefa-específicas | 0,39 | 0,441 ± 0,020 |
| NILC-Metrix | 0,34 | 0,313 ± 0,026 |
| TF-IDF | 0,27 | 0,260 ± 0,007 |
| BERTimbau com ajuste fino (extensão) | — | 0,424 |
| Embedding ajustado + Tarefa-específicas (extensão) | — | 0,469 |

- A ordem geral das representações foi reproduzida (correlação de Spearman de 0,79 com o artigo).
- O híbrido Embedding + Tarefa-específicas, apontado como melhor no artigo, empatou com o Embedding isolado.
- O ajuste fino sozinho não superou o modelo com pesos fixos.
- Com 71 textos distintos no teste, os intervalos de confiança têm largura de cerca de 0,17 e englobam as diferenças entre os melhores modelos, inclusive a vantagem de 0,02 relatada no artigo.

Os detalhes estão no artigo do grupo e nas seções 12 a 16 do notebook.

## Diferenças em relação ao artigo original

- **NILC-Metrix:** usamos 152 métricas, e não 200, porque a versão pública não inclui o parser PALAVRAS.
- **TF-IDF:** a representação tem 3.482 termos, e não 1.000, porque o código original seleciona 1.000 por competência e une as listas.
- **Seleção do modelo:** usamos a melhor época na validação, como o texto do artigo descreve. O código original avalia a última época.
- **Sementes:** usamos 5 sementes fixas (42 a 46) na replicação e 3 (42 a 44) na extensão. O artigo reporta uma única execução, sem semente fixada.
- **Subconjunto não divergente:** a regra não é descrita no artigo. A única que reproduz as 173 avaliações é descartar as redações com divergência maior que 80 pontos na competência 5.

## Referências

- Matos, G. G. de; Feltrim, V. D. Avaliação Automática de Redações do Enem: Um Estudo Empírico sobre Representações Linguísticas e Contextuais. PROPOR 2026.
- Silveira, I. C.; Barbosa, A.; Mauá, D. D. A New Benchmark for Automatic Essay Scoring in Portuguese. PROPOR 2024.
- Neves, M. L. C. Extração e Avaliação de Indicadores Linguísticos no Contexto de Correção Automatizada de Redações Aplicadas ao Enem. TCC, UEM, 2025.
- Leal, S. E. et al. NILC-Metrix: Assessing the Complexity of Written and Spoken Language in Brazilian Portuguese. Language Resources and Evaluation, 2023.
- Souza, F.; Nogueira, R.; Lotufo, R. BERTimbau: Pretrained BERT Models for Brazilian Portuguese. BRACIS 2020.
- Cao, W.; Mirjalili, V.; Raschka, S. Rank Consistent Ordinal Regression for Neural Networks with Application to Age Estimation. Pattern Recognition Letters, 2020.
