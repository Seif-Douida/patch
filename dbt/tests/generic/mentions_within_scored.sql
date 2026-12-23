{#- Neither an aspect's mentions nor the reviews that mention none can outnumber the scored
reviews (mart.daily_aspect_share). -#}
{% test mentions_within_scored(model) %}
select *
from {{ model }}
where
    n_neg_mentions + n_neg_no_reason > n_neg_scored
    or n_pos_mentions + n_pos_no_reason > n_pos_scored
{% endtest %}
