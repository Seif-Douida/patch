-- The reviews Qdrant holds (Phase 3, design D1), with the fields search filters on (design D2),
-- the review's version and a fingerprint of the fields. The nightly index stage compares this
-- table with ops.qdrant_point, its record of what Qdrant holds (design D5): a new version is
-- embedded again, a new fingerprint only updates the fields, and a review that left is deleted.
--
-- Every review of a tracked game that's long enough, whatever its age. A donor game's stay out: it
-- feeds the marts and the causal module, and nobody searches it.
--
-- A table rebuilt each night rather than incremental: an edit or a new score can change any row.
{%- set char_languages = "'" ~ var('index_char_languages') | join("', '") ~ "'" %}

with eligible as (
    select
        f.review_id,
        f.game_key,
        f.date_key,
        f.created_at,
        f.updated_at,
        f.language_key,
        f.voted_up,
        f.playtime_bucket,
        f.first_seen_run_id
    from {{ ref('fact_review') }} as f
    inner join {{ ref('dim_game') }} as g
        on g.game_key = f.game_key and g.role in ('tracked', 'both')
    left join {{ ref('review_text') }} as t
        on t.review_id = f.review_id and f.language_key in ({{ char_languages }})
    where
        (f.language_key in ({{ char_languages }}) and len(t.[text]) >= {{ var('index_min_chars') }})
        or (
            f.language_key not in ({{ char_languages }})
            and f.text_len_words >= {{ var('index_min_words') }}
        )
),

-- The positive labels of each review's latest score, in taxonomy order.
aspects as (
    select
        review_id,
        string_agg(cast(aspect_key as nvarchar(max)), '|') within group (
            order by case aspect_key
                {%- for code in var('aspects') %}
                when '{{ code }}' then {{ loop.index }}
                {%- endfor %}
            end
        ) as aspects
    from {{ ref('bridge_review_aspect') }}
    group by review_id
),

-- Each review version's latest score, by the scoring stage's own rule. Every score is read once, in
-- order: a lookup per review reads the same table page by page, which took 8 to 10 minutes a night
-- once the table outgrew the database's memory (runs 95 and 96, Dec 2026, by the server's metrics).
scores as (
    select
        sc.recommendation_id,
        sc.timestamp_updated,
        sc.model_version,
        row_number() over (
            partition by sc.recommendation_id, sc.timestamp_updated
            order by sc.scored_run_id desc, sc.scored_at desc, sc.model_version desc
        ) as score_rank
    from {{ source('raw', 'review_aspect_score') }} as sc
    where {{ in_current_taxonomy('sc') }}
),

fields as (
    select
        k.review_id,
        k.game_key as appid,
        k.date_key as [day],
        datediff_big(second, '1970-01-01', k.created_at) as created_ts,
        cast(k.language_key as nvarchar(32)) as [language],
        k.voted_up,
        cast(k.playtime_bucket as nvarchar(16)) as playtime_bucket,
        k.first_seen_run_id,
        k.updated_at as [version],
        cast(coalesce(a.aspects, '') as nvarchar(400)) as aspects,
        -- From the scores, not the labels, so a review scored with no positive label still names
        -- the model that said so; null while unscored.
        cast(s.model_version as nvarchar(64)) as aspect_model_version,
        cast('{{ var("index_rules_version") }}' as nvarchar(8)) as rules_version
    from eligible as k
    left join aspects as a on a.review_id = k.review_id
    left join scores as s
        on
            s.recommendation_id = k.review_id
            and s.timestamp_updated = k.updated_at
            and s.score_rank = 1
)

-- The fingerprint covers every field but the version (null fields count as empty).
select
    f.*,
    cast(lower(convert(char(64), hashbytes('SHA2_256', concat(
        f.appid, '|', f.[day], '|', f.created_ts, '|', f.[language], '|', f.voted_up, '|',
        f.playtime_bucket, '|', f.first_seen_run_id, '|', f.aspects, '|',
        f.aspect_model_version, '|', f.rules_version
    )), 2)) as char(64)) as fingerprint
from fields as f
