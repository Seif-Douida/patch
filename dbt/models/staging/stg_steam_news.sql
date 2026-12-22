-- News items with the current classifier version's label (var `classifier_version`).
-- `published_at` is when a patch shipped: its post's time, or, for one posted early, the start of the
-- day its notes name. Until that day comes it keeps its post's time and is no treatment candidate.
select
    n.gid,
    n.appid,
    n.title,
    n.url,
    case
        when
            c.release_day > cast(n.published_at as date)
            and c.release_day <= cast(sysutcdatetime() as date)
            then cast(c.release_day as datetime2(0))
        else n.published_at
    end as published_at,
    n.feedname,
    c.patch_type,
    cast(
        case
            when c.release_day > cast(sysutcdatetime() as date) then 0
            else c.is_treatment_candidate
        end as bit
    ) as is_treatment_candidate,
    c.[rule] as classification_rule,  -- `rule` is a reserved word in T-SQL
    c.ambiguous,
    c.classifier_version
from {{ source('raw', 'steam_news') }} as n
inner join {{ source('raw', 'news_classification') }} as c
    on c.gid = n.gid and c.classifier_version = '{{ var("classifier_version") }}'
