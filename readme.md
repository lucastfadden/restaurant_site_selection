# Where Should a Restaurant Open Next?
Lucas

## The Problem

Opening a restaurant is risky, and location is one of the biggest
decisions an owner makes. Choose a neighborhood with poor
characteristics (too much competition or high costs), and even a good
restaurant can fail. In the data this project examines
(Philadelphia-area Yelp data), about a third of all listed restaurants
have closed.

With this project, I’m seeking to answer two questions: First, what
makes restaurants close, and how much do price, cuisine, ratings,
competition and neighborhood characteristics matter? Second, using those
findings, where should a new restaurant open? I answer the second
question for a Mexican restaurant in the Philadelphia metro area, but
the approach works for any cuisine.

## The Data

This project combines two data sources.

- Yelp Open Dataset: This is Yelp’s free dataset for educational use,
  covering about 150,000 businesses across 11 metro areas. I use the
  business file, which lists each business’s location, star rating,
  review count, category tags, price level, and whether it is still
  open. The data can be downloaded at yelp.com/dataset; the business
  file should be placed in the `data/` folder.
- U.S. Census American Community Survey (2022 5-year estimates): This
  data includes population, median household income, median age and
  median rent for every ZIP code, downloaded through the Census API.
  Running the code requires a free API key from
  api.census.gov/data/key_signup.html, saved as `data/census_key.txt`.

The data files and API key are not included in this repository, because
of the files’ size and Yelp’s terms of use.

## Step 1: Choosing a City

I’ll start by loading the business file from the Yelp Open Dataset. To
give you a little info about the data: it contains about 150,000
businesses across 11 metro areas in the US and Canada, stored in JSON
format, with one business per line. Each business has its name, address,
location, star rating, number of reviews, whether it is still open, its
category tags and attributes like price level.

``` python
import pandas as pd

biz = pd.read_json("data/yelp_academic_dataset_business.json", lines=True)
biz.shape
```

    (150346, 14)

This project focuses on restaurants, so I’ll get rid of the other
businesses.

``` python
rest = biz[biz["categories"].str.contains("Restaurants", na=False)].copy()
rest.shape
```

    (52268, 14)

I’ll have to narrow this project down to a smaller area because the
current dataset of the U.S and Canada is too large. I’ll count
restaurants by state and the share that have closed. Then, I’ll pick an
area.

``` python
summary = (
    rest.groupby("state")
        .agg(n_restaurants=("business_id", "count"),
             share_closed=("is_open", lambda x: 1 - x.mean()))
        .sort_values("n_restaurants", ascending=False)
)
summary.head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | n_restaurants | share_closed |
|-------|---------------|--------------|
| state |               |              |
| PA    | 12641         | 0.361680     |
| FL    | 8731          | 0.321956     |
| TN    | 4352          | 0.303768     |
| MO    | 4247          | 0.358842     |
| IN    | 4150          | 0.316627     |
| LA    | 3640          | 0.356319     |
| NJ    | 3341          | 0.277163     |
| AZ    | 2671          | 0.324972     |
| AB    | 2410          | 0.280498     |
| NV    | 1673          | 0.357442     |

</div>

PA seems like it could be a good fit for this project.

## Step 2: Cleaning the Data

Since the Philadelphia metro area is the most data-rich market in this
Yelp dataset, let’s go with that. It spans Pennsylvania, New Jersey and
Delaware.

``` python
phl = rest[rest["state"].isin(["PA", "NJ", "DE"])].copy()
phl.shape
```

    (16943, 14)

Let’s see what cities are included in the area.

``` python
phl["city"].value_counts().head(15)
```

    city
    Philadelphia       5852
    Wilmington          619
    Cherry Hill         297
    West Chester        280
    Trenton             192
    Bensalem            165
    Norristown          161
    Doylestown          156
    King of Prussia     153
    Newark              146
    Exton               140
    Media               140
    Phoenixville        140
    Pottstown           137
    Lansdale            131
    Name: count, dtype: int64

Philadelphia takes up a ton of the restaurants - city names may be too
broad for comparing locations. ZIP codes will split the areas better, so
I’ll go with that.

I’ll check that the ZIP codes are proper length before I use them
(should be 5 characters long).

``` python
phl["postal_code"].astype(str).str.len().value_counts()
```

    postal_code
    5    16942
    0        1
    Name: count, dtype: int64

Every ZIP is 5 characters except one restaurant with no ZIP. Since a
restaurant without a ZIP can’t be placed in any location analysis, I
drop it. Then, I save the clean ZIPs in a new `zip` column used for the
rest of the project.

``` python
phl = phl[phl["postal_code"].astype(str).str.len() == 5].copy()
phl["zip"] = phl["postal_code"].astype(str)
```

Next, I need a way of easily knowing if a restaurant is closed. I’ll
create a `closed` column, where 1 means the restaurant has closed.

``` python
phl["closed"] = 1 - phl["is_open"]
```

Done.

For the project, I want to know the cuisine-type of each restaurant so I
can investigate the differences between them. That information is likely
in the “categories” column in the Philly restaurant dataset.

``` python
phl["categories"].head()
```

    3     Restaurants, Food, Bubble Tea, Coffee & Tea, B...
    15                    Sushi Bars, Restaurants, Japanese
    19                                  Korean, Restaurants
    28    Cocktail Bars, Bars, Italian, Nightlife, Resta...
    31                      Pizza, Restaurants, Salad, Soup
    Name: categories, dtype: str

Issue: Yelp has no dedicated cuisine column. Each restaurant’s cuisine
is buried among other tags in a single text string. I need to split this
string into a list of separate tags so that cuisines are identifiable.

``` python
phl["cat_list"] = phl["categories"].str.split(", ")
phl["cat_list"].explode().value_counts().head(30)
```

    cat_list
    Restaurants                  16942
    Food                          5020
    Pizza                         2989
    Sandwiches                    2926
    Nightlife                     2405
    American (Traditional)        2372
    Bars                          2296
    Italian                       2057
    American (New)                1931
    Breakfast & Brunch            1805
    Coffee & Tea                  1462
    Burgers                       1411
    Fast Food                     1321
    Chinese                       1270
    Event Planning & Services     1078
    Seafood                       1043
    Mexican                        981
    Delis                          973
    Salad                          931
    Cafes                          807
    Chicken Wings                  771
    Caterers                       747
    Bakeries                       715
    Japanese                       691
    Specialty Food                 664
    Asian Fusion                   559
    Sushi Bars                     546
    Diners                         533
    Desserts                       500
    Pubs                           474
    Name: count, dtype: int64

Each restaurant needs a cuisine, so I’ll create a list of cuisines that
can match to restaurants. To make this, I started with the most common
food-related tags, then checked which tags were most common among
restaurants still labeled “Other” and added the missing cuisines.

``` python
cuisines = ["Pizza", "Cheesesteaks", "Mexican", "Chinese", "Japanese", "Sushi Bars",
            "Italian", "French", "Thai", "Indian", "Vietnamese", "Korean",
            "Asian Fusion", "Mediterranean", "Middle Eastern", "Greek",
            "Caribbean", "Latin American", "Soul Food", "Halal",
            "Steakhouses", "Burgers", "Hot Dogs", "Chicken Wings", "Barbeque",
            "Seafood", "Sandwiches", "Delis", "Breakfast & Brunch", "Diners",
            "Salad", "Vegan", "Vegetarian",
            "Bakeries", "Donuts", "Desserts", "Ice Cream & Frozen Yogurt",
            "Cafes", "Coffee & Tea", "Juice Bars & Smoothies",
            "Food Trucks", "Food Stands",
            "American (Traditional)", "American (New)", "Fast Food",
            "Pubs", "Sports Bars", "Bars"]

def main_cuisine(cats):
    for c in cuisines:
        if c in cats:
            return c
    return "Other"

phl["cuisine"] = phl["cat_list"].apply(main_cuisine)
phl["cuisine"].value_counts()
```

    cuisine
    Pizza                        2989
    Sandwiches                   1488
    Chinese                      1265
    Burgers                      1077
    Mexican                       942
    Italian                       870
    Breakfast & Brunch            797
    American (Traditional)        645
    American (New)                523
    Japanese                      483
    Seafood                       418
    Other                         408
    Delis                         371
    Indian                        341
    Mediterranean                 323
    Chicken Wings                 273
    Steakhouses                   271
    Cheesesteaks                  248
    Bakeries                      245
    Barbeque                      217
    Cafes                         202
    Caribbean                     201
    Diners                        198
    Vietnamese                    185
    Thai                          180
    French                        158
    Soul Food                     153
    Korean                        126
    Hot Dogs                      112
    Sushi Bars                    111
    Donuts                        101
    Salad                          97
    Asian Fusion                   95
    Vegan                          94
    Bars                           94
    Coffee & Tea                   89
    Latin American                 82
    Middle Eastern                 76
    Desserts                       72
    Pubs                           64
    Fast Food                      54
    Ice Cream & Frozen Yogurt      38
    Greek                          36
    Vegetarian                     31
    Halal                          29
    Food Trucks                    24
    Food Stands                    18
    Juice Bars & Smoothies         16
    Sports Bars                    12
    Name: count, dtype: int64

However, the detailed cuisine list above leaves some categories too
small to compare effectively (like donuts or juice bars). I’ll combine
similar categories into broader groups so each group has enough
restaurants.

``` python
groups = {
    "Sushi Bars": "Japanese",
    "Bakeries": "Bakery & Desserts", "Donuts": "Bakery & Desserts",
    "Desserts": "Bakery & Desserts", "Ice Cream & Frozen Yogurt": "Bakery & Desserts",
    "Cafes": "Cafe", "Coffee & Tea": "Cafe", "Juice Bars & Smoothies": "Cafe",
    "Vegan": "Vegan & Vegetarian", "Vegetarian": "Vegan & Vegetarian",
    "Food Trucks": "Food Trucks & Stands", "Food Stands": "Food Trucks & Stands",
    "Pubs": "Bars & Pubs", "Sports Bars": "Bars & Pubs", "Bars": "Bars & Pubs",
    "Middle Eastern": "Mediterranean", "Greek": "Mediterranean",
}

phl["cuisine_group"] = phl["cuisine"].replace(groups)
phl["cuisine_group"].value_counts()
```

    cuisine_group
    Pizza                     2989
    Sandwiches                1488
    Chinese                   1265
    Burgers                   1077
    Mexican                    942
    Italian                    870
    Breakfast & Brunch         797
    American (Traditional)     645
    Japanese                   594
    American (New)             523
    Bakery & Desserts          456
    Mediterranean              435
    Seafood                    418
    Other                      408
    Delis                      371
    Indian                     341
    Cafe                       307
    Chicken Wings              273
    Steakhouses                271
    Cheesesteaks               248
    Barbeque                   217
    Caribbean                  201
    Diners                     198
    Vietnamese                 185
    Thai                       180
    Bars & Pubs                170
    French                     158
    Soul Food                  153
    Korean                     126
    Vegan & Vegetarian         125
    Hot Dogs                   112
    Salad                       97
    Asian Fusion                95
    Latin American              82
    Fast Food                   54
    Food Trucks & Stands        42
    Halal                       29
    Name: count, dtype: int64

Next, I want to pull the price level out of the attributes column; it’s
stored inside a dictionary. The priciness of a restaurant will be useful
information when exploring why a restaurant closes.

``` python
def get_price(attrs):
    if isinstance(attrs, dict):
        return attrs.get("RestaurantsPriceRange2")
    return None

phl["price"] = pd.to_numeric(phl["attributes"].apply(get_price), errors="coerce")
phl["price"].value_counts(dropna=False)
```

    price
    2.0    7494
    1.0    6171
    NaN    2566
    3.0     645
    4.0      66
    Name: count, dtype: int64

I’ll combine the two most expensive tiers, since there are only 59
“\$\$\$\$” restaurants, and label missing prices as “Unknown.”

``` python
price_labels = {1: "$", 2: "$$", 3: "$$$+", 4: "$$$+"}
phl["price_label"] = phl["price"].map(price_labels).fillna("Unknown")
phl["price_label"].value_counts()
```

    price_label
    $$         7494
    $          6171
    Unknown    2566
    $$$+        711
    Name: count, dtype: int64

Now we have some useful data to run analysis on!

## Step 3: What Makes Restaurants Close?

What’s the overall share of Philadelphia-area restaurants that have
closed?

``` python
phl["closed"].mean()
```

    np.float64(0.33951127375752566)

About 34% of the 16,942 restaurants have closed.

Now, let’s investigate closure rate by price level:

``` python
(phl.groupby("price_label")["closed"]
    .agg(["mean", "count"])
    .sort_values("mean", ascending=False))
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|             | mean     | count |
|-------------|----------|-------|
| price_label |          |       |
| \$\$\$+     | 0.504923 | 711   |
| \$\$        | 0.395917 | 7494  |
| \$          | 0.306271 | 6171  |
| Unknown     | 0.208885 | 2566  |

</div>

Closure risk rises with price: half of \$\$\$+ restaurants have closed,
compared to 31% of \$ restaurants.

Now let’s see closure rate by cuisine, only for groups with at least 100
restaurants (so small groups don’t give misleading results)

``` python
by_cuisine = (
    phl.groupby("cuisine_group")["closed"]
       .agg(["mean", "count"])
       .query("count >= 100")
       .sort_values("mean")
)
by_cuisine
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                        | mean     | count |
|------------------------|----------|-------|
| cuisine_group          |          |       |
| Chicken Wings          | 0.190476 | 273   |
| Delis                  | 0.237197 | 371   |
| Steakhouses            | 0.269373 | 271   |
| Pizza                  | 0.274674 | 2989  |
| Caribbean              | 0.278607 | 201   |
| Chinese                | 0.279842 | 1265  |
| Burgers                | 0.280409 | 1077  |
| Mexican                | 0.283439 | 942   |
| Bakery & Desserts      | 0.298246 | 456   |
| Sandwiches             | 0.313172 | 1488  |
| Hot Dogs               | 0.321429 | 112   |
| Seafood                | 0.322967 | 418   |
| Soul Food              | 0.326797 | 153   |
| Cheesesteaks           | 0.338710 | 248   |
| Breakfast & Brunch     | 0.355082 | 797   |
| Japanese               | 0.382155 | 594   |
| American (Traditional) | 0.387597 | 645   |
| Cafe                   | 0.397394 | 307   |
| Other                  | 0.406863 | 408   |
| Bars & Pubs            | 0.411765 | 170   |
| Thai                   | 0.416667 | 180   |
| Italian                | 0.419540 | 870   |
| Korean                 | 0.420635 | 126   |
| Mediterranean          | 0.434483 | 435   |
| Barbeque               | 0.437788 | 217   |
| Vegan & Vegetarian     | 0.456000 | 125   |
| Vietnamese             | 0.486486 | 185   |
| Indian                 | 0.507331 | 341   |
| American (New)         | 0.527725 | 523   |
| Diners                 | 0.545455 | 198   |
| French                 | 0.601266 | 158   |

</div>

Closure rates range from 19% for chicken wings to 60% for French
restaurants.

Let’s visualize these results.

``` python
by_cuisine["mean"].plot.barh(figsize=(8, 8), title="Share of restaurants closed, by cuisine")
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

Now, I’ll explore closure rate by star rating:

``` python
(phl.groupby("stars")["closed"]
    .agg(["mean", "count"]))
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | mean     | count |
|-------|----------|-------|
| stars |          |       |
| 1.0   | 0.302632 | 76    |
| 1.5   | 0.246684 | 377   |
| 2.0   | 0.326185 | 886   |
| 2.5   | 0.391058 | 1588  |
| 3.0   | 0.406830 | 2694  |
| 3.5   | 0.360080 | 4013  |
| 4.0   | 0.315523 | 4342  |
| 4.5   | 0.277404 | 2527  |
| 5.0   | 0.259681 | 439   |

</div>

Closures peak among mid-starred restaurants (41% at 3.0 stars) and are
lower at both ends, suggesting that being mediocre is riskier than being
either excellent or cheap and convenient.

What about closure rate by number of reviews, grouped into ranges?

``` python
phl["review_bucket"] = pd.cut(phl["review_count"],
                              bins=[0, 25, 100, 250, 10000],
                              labels=["5–25", "26–100", "101–250", "250+"])

phl.groupby("review_bucket", observed=True)["closed"].agg(["mean", "count"])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|               | mean     | count |
|---------------|----------|-------|
| review_bucket |          |       |
| 5–25          | 0.405566 | 7582  |
| 26–100        | 0.323001 | 6065  |
| 101–250       | 0.237158 | 2336  |
| 250+          | 0.171011 | 959   |

</div>

Closure rates fall steadily with increased review count, from 41% (5–25
reviews) to 17% (250+), though it’s important to note that closed
restaurants also stop collecting reviews.

Looking at all of the results in this “What Makes Restaurants Close?”
section, the safest restaurant is cheap, convenient and well-liked; the
riskiest is pricey, sit-down and average.

## Step 4: Measuring Competition

Now, I want to take a look at how competition affects restaurants.

I’ll start by summarizing each ZIP code: how many restaurants it has,
what share closed, and their average rating. I’ll only keep ZIPs with at
least 20 restaurants so the rates are reliable.

``` python
zip_stats = (
    phl.groupby("zip")
       .agg(n_restaurants=("business_id", "count"),
            share_closed=("closed", "mean"),
            avg_stars=("stars", "mean"))
       .query("n_restaurants >= 20")
       .sort_values("n_restaurants", ascending=False)
)
zip_stats.head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | n_restaurants | share_closed | avg_stars |
|-------|---------------|--------------|-----------|
| zip   |               |              |           |
| 19107 | 590           | 0.452542     | 3.669492  |
| 19147 | 549           | 0.526412     | 3.851548  |
| 19103 | 482           | 0.502075     | 3.654564  |
| 19104 | 423           | 0.416076     | 3.510638  |
| 19106 | 301           | 0.538206     | 3.614618  |
| 19148 | 276           | 0.344203     | 3.695652  |
| 19123 | 232           | 0.439655     | 3.691810  |
| 19102 | 199           | 0.472362     | 3.417085  |
| 19406 | 192           | 0.395833     | 3.239583  |
| 19130 | 175           | 0.400000     | 3.702857  |

</div>

For each restaurant, I want to see how many other restaurants of the
same cuisine are in its ZIP code. I can do this by attaching each
group’s count to every restaurant in that group.

``` python
phl["same_cuisine_in_zip"] = (
    phl.groupby(["zip", "cuisine_group"])["business_id"].transform("count") - 1
)
phl[["name", "zip", "cuisine_group", "same_cuisine_in_zip"]].head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | name | zip | cuisine_group | same_cuisine_in_zip |
|----|----|----|----|----|
| 3 | St Honore Pastries | 19107 | Bakery & Desserts | 22 |
| 15 | Tuna Bar | 19106 | Japanese | 24 |
| 19 | BAP | 19147 | Korean | 2 |
| 28 | Bar One | 19147 | Italian | 54 |
| 31 | DeSandro on Main | 19127 | Pizza | 22 |
| 33 | Ardmore Pizza | 19003 | Pizza | 14 |
| 35 | Craft Hall | 19123 | Bakery & Desserts | 1 |
| 36 | Cheeseburger In Paradise | 19341 | Burgers | 17 |
| 49 | Core de Roma | 19004 | Italian | 4 |
| 64 | Doc Magrogan's Oyster House - West Chester | 19380 | Seafood | 3 |

</div>

What are the most crowded ZIP and cuisine combinations?

``` python
(phl.groupby(["zip", "cuisine_group"])
    .size()
    .sort_values(ascending=False)
    .head(10))
```

    zip    cuisine_group
    19107  Chinese          115
    19147  Mexican           56
           Italian           55
    19104  Pizza             54
    19147  Pizza             54
    19107  Sandwiches        53
    19103  Sandwiches        53
    19104  Sandwiches        51
    19020  Pizza             41
    19107  Japanese          40
    dtype: int64

Chinese, by a lot.

Now I want to see if there’s a relationship between a restaurant’s
same-cuisine competitors and closure rate.

``` python
phl["competition"] = pd.cut(phl["same_cuisine_in_zip"],
                            bins=[-1, 0, 2, 5, 10, 1000],
                            labels=["0", "1–2", "3–5", "6–10", "11+"])

phl.groupby("competition", observed=True)["closed"].agg(["mean", "count"])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|             | mean     | count |
|-------------|----------|-------|
| competition |          |       |
| 0           | 0.306112 | 1996  |
| 1–2         | 0.327823 | 3569  |
| 3–5         | 0.326343 | 3481  |
| 6–10        | 0.318789 | 3071  |
| 11+         | 0.384663 | 4825  |

</div>

Based on these results, competition matters only at saturation: closure
rates stay near 32% with up to 10 same-cuisine rivals in a ZIP, then
rise to 38% at 11+.

Which cuisines face the most competition by average number of
same-cuisine competitors in their zip?

``` python
(phl.groupby("cuisine_group")["same_cuisine_in_zip"]
    .mean()
    .sort_values(ascending=False)
    .head(15))
```

    cuisine_group
    Chinese                   17.375494
    Pizza                     17.019739
    Sandwiches                13.580645
    Mexican                   10.685775
    Italian                   10.648276
    Japanese                  10.306397
    Mediterranean              8.800000
    Breakfast & Brunch         7.882058
    American (New)             7.479924
    Burgers                    6.765088
    Vietnamese                 6.475676
    Indian                     5.260997
    French                     5.253165
    American (Traditional)     5.072868
    Korean                     4.793651
    Name: same_cuisine_in_zip, dtype: float64

Chinese and pizza average 17 other same-cuisine restaurants in their
ZIP.

My analysis on competition shows that restaurants in saturated
same-cuisine areas are at higher risk of closure. However, the previous
section showed that cheap, popular cuisines like Chinese and pizza,
which are also the most saturated, are among the safest from closure.
These factors overlap, so to isolate competition’s effect, I compare
restaurants of the same cuisine.

This is the closure rate by competition level, within each of the
largest cuisines.

``` python
top = ["Pizza", "Chinese", "Sandwiches", "Burgers", "Mexican", "Italian"]

(phl[phl["cuisine_group"].isin(top)]
    .pivot_table(index="cuisine_group", columns="competition",
                 values="closed", aggfunc="mean", observed=True)
    .round(2))
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| competition   | 0    | 1–2  | 3–5  | 6–10 | 11+  |
|---------------|------|------|------|------|------|
| cuisine_group |      |      |      |      |      |
| Burgers       | 0.28 | 0.26 | 0.23 | 0.30 | 0.35 |
| Chinese       | 0.10 | 0.21 | 0.22 | 0.26 | 0.42 |
| Italian       | 0.40 | 0.37 | 0.37 | 0.44 | 0.47 |
| Mexican       | 0.14 | 0.25 | 0.30 | 0.28 | 0.33 |
| Pizza         | 0.07 | 0.15 | 0.20 | 0.22 | 0.31 |
| Sandwiches    | 0.09 | 0.21 | 0.26 | 0.25 | 0.42 |

</div>

Within the same cuisine, competition still has a strong effect. Closure
rates rise from 7–14% with no same-cuisine rivals to 31–42% with 11 or
more for pizza, Chinese, sandwiches and Mexican. Competition is a real
driver of restaurant closure, though part of the effect may come from
crowded urban ZIPs having higher rents and more turnover.

## Step 5: Adding Demographics

I now want to take a look at the demand side of things: how many people
live in each ZIP and what they can spend? This way, I can judge whether
a location can support a new restaurant.

I can also pull data on an area’s living costs to see if that plays a
factor.

I’ll use the Census Bureau’s American Community Survey to get
population, income, age and rent for every ZIP code. I’ll keep ZIP codes
as text so leading zeros aren’t lost.

``` python
census_key = open("data/census_key.txt").read().strip()

url = ("https://api.census.gov/data/2022/acs/acs5"
       "?get=B01003_001E,B19013_001E,B01002_001E,B25064_001E"
       "&for=zip%20code%20tabulation%20area:*"
       f"&key={census_key}")

raw = pd.read_json(url, dtype=False)
raw.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | 0           | 1           | 2           | 3           | 4                        |
|-----|-------------|-------------|-------------|-------------|--------------------------|
| 0   | B01003_001E | B19013_001E | B01002_001E | B25064_001E | zip code tabulation area |
| 1   | 16834       | 17526       | 44.0        | 401         | 00601                    |
| 2   | 37642       | 20260       | 45.2        | 459         | 00602                    |
| 3   | 49075       | 17703       | 45.0        | 448         | 00603                    |
| 4   | 5590        | 19603       | 46.2        | 394         | 00606                    |

</div>

The Census doesn’t return readable column names. The first row of the
data holds codes that represent variables: B01003_001E (total
population), B19013_001E (median household income), B01002_001E (median
age) and B25064_001E (median rent). I’ll drop that row and rename each
column with a readable name, per the codes.

``` python
census = raw[1:].copy()
census.columns = ["population", "median_income", "median_age", "median_rent", "zip"]
census.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | population | median_income | median_age | median_rent | zip   |
|-----|------------|---------------|------------|-------------|-------|
| 1   | 16834      | 17526         | 44.0       | 401         | 00601 |
| 2   | 37642      | 20260         | 45.2       | 459         | 00602 |
| 3   | 49075      | 17703         | 45.0       | 448         | 00603 |
| 4   | 5590       | 19603         | 46.2       | 394         | 00606 |
| 5   | 25542      | 22796         | 44.4       | 524         | 00610 |

</div>

I need to convert numbers that are stored as text back to numbers. Also
I need to change some of the values: the Census uses codes (like
-666666666) for missing values. I’ll convert those to missing values.

``` python
for col in ["population", "median_income", "median_age", "median_rent"]:
    census[col] = pd.to_numeric(census[col], errors="coerce")
    census.loc[census[col] < 0, col] = None

census.describe()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | population    | median_income | median_age   | median_rent  |
|-------|---------------|---------------|--------------|--------------|
| count | 33774.000000  | 30621.000000  | 32853.000000 | 26143.000000 |
| mean  | 9900.097027   | 73132.626368  | 43.002837    | 1088.410817  |
| std   | 14908.088606  | 31359.582064  | 9.667689     | 482.429681   |
| min   | 0.000000      | 2499.000000   | 2.000000     | 99.000000    |
| 25%   | 649.250000    | 53466.000000  | 37.100000    | 765.000000   |
| 50%   | 2656.000000   | 66993.000000  | 41.900000    | 944.000000   |
| 75%   | 13329.000000  | 85313.000000  | 48.100000    | 1281.000000  |
| max   | 134008.000000 | 250001.000000 | 93.000000    | 3501.000000  |

</div>

I’ll merge zip_stats from the “Measuring Competition” section with this
census data so we have complete zip-level data in one table. This will
be useful for scoring locations at the end of the project.

``` python
zip_demo = zip_stats.reset_index().merge(census, on="zip", how="left")
zip_demo["rest_per_1k"] = zip_demo["n_restaurants"] / zip_demo["population"] * 1000
zip_demo.head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | zip | n_restaurants | share_closed | avg_stars | population | median_income | median_age | median_rent | rest_per_1k |
|----|----|----|----|----|----|----|----|----|----|
| 0 | 19107 | 590 | 0.452542 | 3.669492 | 15232.0 | 67690.0 | 31.1 | 1610.0 | 38.734244 |
| 1 | 19147 | 549 | 0.526412 | 3.851548 | 39100.0 | 105233.0 | 35.9 | 1608.0 | 14.040921 |
| 2 | 19103 | 482 | 0.502075 | 3.654564 | 25705.0 | 93740.0 | 35.3 | 1935.0 | 18.751216 |
| 3 | 19104 | 423 | 0.416076 | 3.510638 | 53679.0 | 33766.0 | 22.9 | 1225.0 | 7.880177 |
| 4 | 19106 | 301 | 0.538206 | 3.614618 | 14012.0 | 128173.0 | 39.4 | 2091.0 | 21.481587 |
| 5 | 19148 | 276 | 0.344203 | 3.695652 | 50324.0 | 71533.0 | 37.0 | 1389.0 | 5.484461 |
| 6 | 19123 | 232 | 0.439655 | 3.691810 | 18474.0 | 91092.0 | 33.3 | 1611.0 | 12.558190 |
| 7 | 19102 | 199 | 0.472362 | 3.417085 | 5635.0 | 108350.0 | 30.7 | 2270.0 | 35.314996 |
| 8 | 19406 | 192 | 0.395833 | 3.239583 | 28826.0 | 106952.0 | 36.2 | 1844.0 | 6.660654 |
| 9 | 19130 | 175 | 0.400000 | 3.702857 | 30280.0 | 102279.0 | 33.8 | 1789.0 | 5.779392 |

</div>

Check how many ZIPs didn’t match the census data.

``` python
zip_demo["population"].isna().sum()
```

    np.int64(2)

2 zips didn’t match the census data, that’s fine.

Now, I want to find out whether a neighborhood’s wealth affects
restaurant survival. I’ll attach each ZIP’s census data to every
restaurant in that ZIP, then split the restaurants into four equal-sized
groups by their neighborhood’s median income. Then, I’ll compare closure
rates across this group.

``` python
phl_demo = phl.merge(census, on="zip", how="left")

phl_demo["income_group"] = pd.qcut(phl_demo["median_income"], 4,
                                   labels=["Low", "Lower-mid", "Upper-mid", "High"])
phl_demo.groupby("income_group", observed=True)["closed"].agg(["mean", "count"])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|              | mean     | count |
|--------------|----------|-------|
| income_group |          |       |
| Low          | 0.310289 | 4354  |
| Lower-mid    | 0.312129 | 4040  |
| Upper-mid    | 0.364264 | 4203  |
| High         | 0.367961 | 4120  |

</div>

Interesting; restaurants in richer neighborhoods are slightly more
likely to close.

I’ll do the same comparison for rent levels.

``` python
phl_demo["rent_group"] = pd.qcut(phl_demo["median_rent"], 4,
                                 labels=["Low", "Lower-mid", "Upper-mid", "High"])
phl_demo.groupby("rent_group", observed=True)["closed"].agg(["mean", "count"])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|            | mean     | count |
|------------|----------|-------|
| rent_group |          |       |
| Low        | 0.279075 | 4196  |
| Lower-mid  | 0.289313 | 4248  |
| Upper-mid  | 0.387247 | 4093  |
| High       | 0.404358 | 4130  |

</div>

Similar results. Higher rent is associated with higher closure rates.

## Step 6: Scoring Locations

Using the data I have collected so far, I want to recommend where a new
restaurant should open. Because the best location depends on what is
being opened, I score ZIP codes for one restaurant concept at a time,
starting with Mexican food, which has plenty of restaurants to learn
from and a below-average closure rate.

I score each ZIP on four factors, each based on an earlier finding.
Demand is measured by population, since more residents means more
potential customers. Competition is measured by the number of open
restaurants of the same cuisine per 10,000 residents, since same-cuisine
competition raised closure rates in Step 4. Risk is measured by the
share of the ZIP’s restaurants that have closed, since some areas are
tougher for any restaurant. Cost is measured by median rent, since
higher-rent ZIPs had higher closure rates in Step 5. I took ZIPs that
are already saturated out of contention (having 11 or more open
restaurants of the same cuisine) since closures jumped at that level.

To combine the factors fairly, I convert each into a percentile rank
from 0 to 1, where higher is always better, and average the four. This
puts all factors on the same scale, so no single one dominates just
because its numbers are larger. The highest-scoring ZIPs are the
strongest candidates for a new location.

Remember, this code can score locations for any concept of restaurant.
For this run-through, we’ll do Mexican.

``` python
concept = "Mexican"
```

I need to create the competition measurement for the location’s score.
I’ll count the concept’s currently open restaurants in each ZIP. Only
open restaurants count as competition, since closed ones are no longer
competing for customers.

``` python
concept_open = (
    phl[(phl["cuisine_group"] == concept) & (phl["closed"] == 0)]
       .groupby("zip")
       .size()
       .reset_index(name="concept_open")
)
concept_open.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | zip   | concept_open |
|-----|-------|--------------|
| 0   | 08002 | 5            |
| 1   | 08007 | 1            |
| 2   | 08009 | 2            |
| 3   | 08012 | 2            |
| 4   | 08021 | 3            |

</div>

I need one table that holds everything used to score each ZIP. I add
each ZIP’s count of open Mexican restaurants to the ZIP table (via a
merge), which already has its population, income, rent and closure rate,
and fill in 0 for ZIPs with no Mexican restaurants. I then remove ZIPs
with fewer than 5,000 residents as those can be considered “special
cases.” Finally, I divide each count by population to get Mexican
restaurants per 10,000 residents, so large and small ZIPs can be
compared fairly.

``` python
score = zip_demo.merge(concept_open, on="zip", how="left")
score["concept_open"] = score["concept_open"].fillna(0)
score = score[score["population"] >= 5000].copy()
score["concept_per_10k"] = score["concept_open"] / score["population"] * 10000
score.shape
```

    (195, 11)

I remove saturated ZIPs, where the concept already has 11 or more open
restaurants, since Step 4 showed that closures jump at that level. These
ZIPs are not in contention.

``` python
score = score[score["concept_open"] < 11].copy()
score.shape
```

    (187, 11)

Ok, now let’s create my percentile scoring system. I convert each factor
into a percentile rank from 0 to 1, where higher is always better. For
competition, risk, and cost, lower raw values are better, so the fix is
to subtract the rank from 1.

``` python
score["demand_score"] = score["population"].rank(pct=True)
score["competition_score"] = 1 - score["concept_per_10k"].rank(pct=True)
score["risk_score"] = 1 - score["share_closed"].rank(pct=True)
score["cost_score"] = 1 - score["median_rent"].rank(pct=True)
```

I average the four scores into one total, weighting each factor equally.

``` python
parts = ["demand_score", "competition_score", "risk_score", "cost_score"]
score["total_score"] = score[parts].mean(axis=1)
```

Here are the top 10 ZIPs for a new restaurant of the chosen concept:

``` python
top10 = score.sort_values("total_score", ascending=False).head(10)
top10[["zip", "total_score", "population", "concept_open",
       "share_closed", "median_rent", "median_income"]]
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | zip | total_score | population | concept_open | share_closed | median_rent | median_income |
|----|----|----|----|----|----|----|----|
| 125 | 19139 | 0.920455 | 46041.0 | 0.0 | 0.152174 | 1056.0 | 36730.0 |
| 81 | 19124 | 0.895722 | 72919.0 | 1.0 | 0.211268 | 1037.0 | 44683.0 |
| 107 | 19140 | 0.885027 | 53996.0 | 3.0 | 0.089286 | 1049.0 | 30946.0 |
| 94 | 19144 | 0.883690 | 47454.0 | 1.0 | 0.190476 | 1041.0 | 41078.0 |
| 161 | 08618 | 0.876337 | 39047.0 | 0.0 | 0.200000 | 1084.0 | 45334.0 |
| 164 | 19013 | 0.865642 | 34456.0 | 0.0 | 0.206897 | 995.0 | 38237.0 |
| 123 | 19151 | 0.856283 | 33553.0 | 0.0 | 0.191489 | 1065.0 | 53328.0 |
| 75 | 19111 | 0.850267 | 67149.0 | 1.0 | 0.216216 | 1165.0 | 57853.0 |
| 171 | 19141 | 0.846925 | 34239.0 | 1.0 | 0.185185 | 956.0 | 37053.0 |
| 68 | 19120 | 0.841578 | 71360.0 | 4.0 | 0.204545 | 1132.0 | 46505.0 |

</div>

## Step 7: Recommendation

Let’s visualize the recommendations by showing where the top ZIPs sit
within the metro area. Yelp doesn’t give ZIP boundaries, but every
restaurant has coordinates, so I’ll place each ZIP at the average
location of its restaurants. The gray dots are all restaurants in the
data, which outline the metro, and the red dots are the top 10 ZIPs.

``` python
import matplotlib.pyplot as plt

zip_centers = phl.groupby("zip")[["latitude", "longitude"]].mean()
top_centers = zip_centers.loc[top10["zip"]]

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(phl["longitude"], phl["latitude"], s=1, color="lightgray")
ax.scatter(top_centers["longitude"], top_centers["latitude"], s=80, color="red")
for z, row in top_centers.iterrows():
    ax.annotate(z, (row["longitude"], row["latitude"]),
                xytext=(5, 5), textcoords="offset points")
ax.set_title(f"Top 10 ZIPs for a new {concept} restaurant")
ax.set_axis_off()
plt.show()
```

![](readme_files/figure-commonmark/cell-42-output-1.png)

### Where to open

The strongest locations for a new Mexican restaurant are large,
lower-rent residential neighborhoods outside Center City. The top pick,
19139 in West Philadelphia, has over 46,000 residents, no open Mexican
restaurants, and a restaurant closure rate of just 15%. It is followed
by 19124, with nearly 73,000 residents and only one Mexican restaurant,
and 19140, which has the lowest closure rate in the top 10 at 9%.

These ZIPs score well because they combine large populations with little
Mexican competition, low rents and lower-than-average closure rates.
However, because the score rewards low rent but does not account for
income, most top picks are lower-income areas. Given that inexpensive
restaurants survived best in this analysis, these locations suit an
affordable, takeout-friendly Mexican concept rather than an upscale one.
An area with no Mexican restaurants could also signal low demand for
Mexican food specifically, so on-the-ground research would be needed
before committing.

### What makes restaurants close

Across the Philadelphia area, restaurants were most likely to close when
they were expensive, sit-down, middling in quality, located in high-rent
areas, or surrounded by many restaurants of the same cuisine. The most
resilient restaurants were cheap, convenient and well-liked.

### Limitations

- Yelp is a sample. The dataset doesn’t include every restaurant in the
  metro, so competitor counts are likely undercounts.
- Closure is a snapshot. `is_open` shows whether a restaurant was open
  when the data was collected, not when it closed, so older restaurants
  have had more time to close.
- There is no revenue data. Population and closure rates stand in for
  demand and risk, but they don’t measure how much money a restaurant
  would make.
- Residents aren’t the only customers. Census population counts people
  who live in a ZIP, not commuters or visitors, which undervalues busy
  commercial areas.
- The weights are a judgment call. All four factors are weighted
  equally. A real business might weight them differently based on its
  own priorities, which could change the rankings.

### Next steps

With more time, this analysis could add foot-traffic data to capture
workers and visitors, include income in the location score, use
distances between restaurants instead of ZIP codes to measure
competition more precisely, and compare the recommended ZIPs across
other cuisines by changing the `concept` variable.
