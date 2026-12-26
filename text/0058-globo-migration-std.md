# RFC: stdlib para migração de pipelines de dados e agentes (família Globo)

* Status: draft | accepted | implemented | rejected
* Pull request: #
* Implementation: `telvax/telvax` issues #696–#705; trabalho local em `~/telvax` e `~/globo-telvax`

## Summary

Adicionar à stdlib as peças necessárias para migrar pipelines reais de dados/ML/IA escritos em
Python (PySpark→BigQuery, pandas/NumPy/scikit-learn e gateways FastAPI) sem glue code nem
ponte Python↔JVM: reduções de tensor e `.npy`, clustering e medoid nativos, regex com
backreferences + HTML/emoji, UDFs nativas em `std.table.sql`, batch tokenizer + ONNX `i64`,
ADC/GCS/BigQuery, tool calling/structured output no cliente LLM e paralelismo configurável
de `std.table.sql`.

## Motivation

A pasta `~/globo` tem 37 repos Python (1.103 arquivos `.py`). Antes deste trabalho, nenhum
podia ser migrado para Telvax mantendo paridade e sendo >=2× mais rápido no processo completo:

- `co040-empatia` (`drift.py`, NumPy): exigia `quantile`, `searchsorted`, `bincount`, `norm` e um
  kernel de medoid sem materializar `[N, N]`;
- `co044-topic-modeling` (BERTopic/KMeans) e `co059-pdi` (MMR): exigiam regex com backreference
  (`r'([^kb])\1{2,}'`), `html.unescape`, `emoji`, KMeans/silhouette e `.npy`;
- os 10 ETLs com transform PySpark real (`co001`, `co008`, `co012`, `co023`, `co025`, `co026`,
  `co027`, `co036`, `co041`, `co050`) exigem UDFs nativas (`aniso8601`, `unicodedata`,
  Levenshtein, `json.loads`), janelas SQL e paralelismo;
- os agentes/gateways (`co063`, `co064`, `co059`, `co066`, `au*`) exigem tool calling,
  `response_format` e conectores GCP com ADC/Workload Identity.

## Design

O que já está implementado no checkout local (`~/telvax`, issue por issue):

1. **Tensor e ML** (#696, #699): `std.tensor.{sqrt, clip, cumsum, argsort, argmin, searchsorted,
   bincount, quantile, unique_counts, pairwise_distances, from_vec_dyn, reshape_as, load_npy,
   save_npy}`, `std.ml.{medoid, kmeans, kmeans_probabilities, silhouette_score,
   silhouette_precomputed}`. `zip` com broadcasting sem `gather` intermediário.
2. **Texto** (#698): `std.text` passou a usar `fancy-regex 0.17` (backreferences/lookaround);
   `replace_all` aceita `\1` Python; novos `std.text.{unescape_html, remove_emoji}`.
3. **SQL nativo** (#703): UDFs registradas em `std.table.sql`: `tvx_iso_duration`,
   `tvx_nfd`, `tvx_strip_accents`, `tvx_levenshtein`, `tvx_json_text`.
4. **Paralelismo SQL** (#705): `TELVAX_THREADS` (padrão `min(available_parallelism, 4)`)
   controla os worker threads e o `target_partitions` do DataFusion; `TELVAX_THREADS=1`
   preserva o modo single-thread.
5. **ONNX/tokenizer** (#697): `std.tokenize.encode_batch(tokenizer, texts, max_length,
   pad_to_max?) -> (Tensor[i64, N, L], Tensor[i64, N, L])`; `std.onnx.from_tensor` aceita
   `Tensor[i64, ..]`.
6. **GCP** (#700): `std.gcp.{access_token, gcs_read, gcs_write, bigquery_query}` com cadeia
   ADC (`GOOGLE_OAUTH_ACCESS_TOKEN`/`ACCESS_TOKEN`, service account JSON → JWT RS256, metadata
   server / Workload Identity).
7. **LLM** (#701): `OpenAIClient.{with_tools, tool_choice, response_format}`,
   `LlmReply.tool_calls()`, `TELVAX_LIVE=1` em `telvax run`.

Exemplo (port de `co041/topic_modeling_posts.py`, uma única query nativa):

```telvax
let final: Table[Out] = origens.sql("""
    WITH topics AS (
      SELECT id_post, nm_topic, COUNT(id_comment) AS qt_comentarios
      FROM t WHERE nm_topic IS NOT NULL GROUP BY id_post, nm_topic
    ), agg AS (
      SELECT id_post, string_agg(CONCAT(nm_topic, ':', CAST(qt_comentarios AS VARCHAR)),
             '|' ORDER BY nm_topic) AS st_topics FROM topics GROUP BY id_post
    )
    SELECT u.dt_partition, u.id_post, u.ds_text, u.qt_likes, a.st_topics
    FROM u LEFT JOIN agg a ON u.id_post = a.id_post
    WHERE u.dt_partition = '2026-03-12' ORDER BY u.id_post
""", posts)
```

Erros: funções de IO/ADC devolvem `Result[T, Text]` em vez de exceções; UDFs SQL devolvem
`NULL` em entrada inválida/nula; `std.tokenize.encode_batch` devolve `Err` em tokenizer
ausente ou `max_length <= 0`.

## Alternatives

- Manter UDFs Python via PyO3/PySpark: preserva a ponte Python↔JVM que custa ~2,3 s de
  startup + serialização por linha; rejeitado.
- Reescrever os ETLs em BigQuery SQL puro: não resolve os kernels de ML/ONNX nem os gateways,
  e não permite binário único local; complementar, não substituto.
- Usar `regex` crate puro (sem `fancy-regex`): não suporta `([^kb])\1{2,}` do `co044`;
  rejeitado.

## Open questions

- Nomes estáveis para as UDFs SQL (`tvx_*` vs `std.*`) e se devem ser documentadas em
  `docs/reference/std.md`.
- `std.gcp` deve virar pacote de capacidade `tvpm` (como `onnx-runtime`) ou entrar no binário
  principal?
- Quais UDFs adicionais de janela/struct/explode (#704) entram antes de 2.0.
- Política de `TELVAX_THREADS` em servidores `@endpoint` (por request vs global).

## Evidence (medido localmente, sem números estimados)

Apple M4, Telvax `1.0.0` release, PySpark 4.3 / Java 21, 1 warm-up + mediana de 7 processos
completos, SHA-256 canônico idêntico em todos os casos:

| Carga | Python/Spark | Telvax | Speedup |
|---|---:|---:|---:|
| `co040/drift.py` N=2000 | 46,429 ms | 17,717 ms | 2,62× |
| `co040/drift.py` N=5000 | 305,599 ms | 65,486 ms | 4,67× |
| `co044` pré-processamento 20k comentários | 543,90 ms | 95,96 ms | 5,67× |
| `co059` MMR 3000×384 | 80,2 ms | 39,4 ms | 2,03× |
| `co066` forecasting/significance | 394,949 ms | 11,336 ms | 34,84× |
| `co041/topic_modeling_posts.py` 10k | 4.379 s | 29,6 ms | 147,76× |
| `co041/topic_modeling_posts.py` 100k | 4.901 s | 158,9 ms | 30,83× |
| `co041/topic_modeling_posts.py` 1M | 5.366 s | 1.199 s | 4,47× |
| `co041/topic_modeling_posts.py` 2M | 7.054 s | 2.638 s | 2,67× |
| `co041/topic_modeling_comments.py` 100k | 4.397 s | 23,9 ms | 184,21× |
| `co041/topic_modeling_comments.py` 1M | 4.872 s | 83,9 ms | 58,08× |
| `co041/topic_modeling_comments.py` 5M | 7.897 s | 406,2 ms | 19,44× |

Ressalvas: `co044/cluster.py` não atingiu 2× nem paridade de `best_k` em N>=500; acima de
~2–3M linhas o ganho de `topic_modeling_posts.py` cai abaixo de 2× (#705). Todos os números
e derrotas estão em `~/globo-telvax/README.md` e nos READMEs das pastas por repo.
