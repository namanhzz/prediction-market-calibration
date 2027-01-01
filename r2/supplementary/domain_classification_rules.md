# Domain Classification Rules

This document describes the domain classification systems used for Kalshi and Polymarket markets.

## 1. Kalshi: Prefix-Based Taxonomy

Kalshi markets are classified by extracting the alphanumeric prefix from the `event_ticker` field using:

```sql
regexp_extract(event_ticker, '^([A-Z0-9]+)', 1)
```

For example, `KXNFLGAME-25-AFC-CHI-DET` yields the prefix `KXNFLGAME`.

The classifier checks 109 reviewed complete series identifiers first. It removes the optional leading `KX` for this exact lookup. For example, `KXFEDDECISION` matches `FEDDECISION` and is assigned to Finance. If no exact rule applies, the classifier takes the first case-insensitive substring match in the 509-entry `SUBCATEGORY_PATTERNS` table. Both lookups return a `(group, category, subcategory)` triple.

I checked candidate substring overlaps against archived Kalshi event tickers and their market titles. The exact rules correct assignments such as Fed rate decisions, Super Bowl advertisements, and film ratings. A rate-decision series is assigned to Finance, while Super Bowl advertisements and Rotten Tomatoes scores are assigned to Entertainment. Electoral College outcome series remain in Politics. See `EXACT_SERIES_PATTERNS` in `src/classify.py` for the complete list of reviewed identifiers and assignments.

### `get_group()` and `get_hierarchy()`

```python
def get_hierarchy(category: str) -> tuple:
    cat_upper = category.upper()
    exact = EXACT_SERIES_HIERARCHY.get(cat_upper.removeprefix("KX"))
    if exact is not None:
        return exact
    for pattern, group, cat, subcat in SUBCATEGORY_PATTERNS:
        if pattern in cat_upper:
            return (group, cat, subcat)
    return ("Other", "Other", category)

def get_group(category: str) -> str:
    return get_hierarchy(category)[0]
```

### Domain Composition

The Kalshi calibration sample includes markets assigned to the six domains below. Markets assigned to any other domain are excluded from that sample.

| Domain | Principal Ticker Prefixes | Description |
|--------|--------------------------|-------------|
| Sports | `NFLGAME`, `NBAGAME`, `MLBGAME`, `NCAAFGAME`, `NCAAMBGAME`, `NHLGAME`, `WNBAGAME`, `UFCFIGHT`, `ATPMATCH`, `PGATOUR`, `EPLGAME` | Game outcomes, spreads, totals, player props |
| Crypto | `BTCD`, `BTCMAXY`, `ETHD`, `ETHMAXY`, `DOGE`, `SOL`, `XRP`, `SHIBA`, `COIN` | Daily/weekly price moves, token prices |
| Politics | `PRES`, `SENATEAZ`, `HOUSEMOV`, `GOVPARTYVA`, `TRUMP`, `BIDEN`, `CABINET`, `MAYORNYCPARTY`, `ELECTION` | Elections, administration actions, policy |
| Finance | `FEDDECISION`, `INXU`, `NASDAQ100U`, `TNOTE`, `USDJPY`, `GAS`, `CPI`, `IPO`, `TARIFF` | Index moves, Fed decisions, macro indicators |
| Weather | `HIGHNY`, `RAINNYC`, `SNOW`, `TORNADO`, `HURCAT`, `ARCTICICE`, `WEATHER` | Temperature, precipitation, severe weather |
| Entertainment | `OSCAR`, `EMMY`, `GRAMMY`, `NETFLIX`, `RTMINECRAFT`, `RTSNOWWHITE`, `SPOTIFY` | Awards, streaming, film ratings |

The reviewed exact matches and the ordered fallback taxonomy are both in `src/classify.py`.

---

## 2. Polymarket: Regex Title Matching

Polymarket lacks structured ticker prefixes, so markets are classified by applying compiled regex patterns to the market `title` (question) field. First match wins; patterns are ordered by specificity.

### Sports

```
(?i)\b(NFL|NBA|MLB|NHL|UFC|MMA|boxing|tennis|golf|F1|Formula 1|NASCAR|
Super Bowl|World Series|Stanley Cup|NCAA|March Madness|
Premier League|Champions League|La Liga|Serie A|Bundesliga|Ligue 1|
Europa League|World Cup|Copa America|MLS|WNBA|PGA|ATP|WTA|
Grand Slam|Wimbledon|US Open|Australian Open|French Open|
Ryder Cup|Olympics|Olympic|medal|
playoff|postseason|All[- ]Star|MVP|Cy Young|Heisman|
touchdown|home run|strikeout|rushing yards|rebound|assist|
point spread|moneyline|sack|interception|three-pointer|
batting average|ERA|free throw|penalty kick|
49ers|Packers|Chiefs|Eagles|Cowboys|Patriots|Dolphins|Bills|Ravens|Bengals|
Lakers|Celtics|Warriors|Bucks|Nuggets|Knicks|76ers|Heat|Nets|Suns|
Yankees|Dodgers|Braves|Astros|Mets|Red Sox|Cubs|Phillies|Padres|
Maple Leafs|Bruins|Rangers|Lightning|Avalanche|Panthers|Oilers|
Arsenal|Liverpool|Manchester|Chelsea|Barcelona|Real Madrid|Bayern|Juventus|
game \d|win.*series|win.*championship|win.*title)\b
```

### Politics

```
(?i)\b(president|presidential|election|senate|congress|governor|
democrat|republican|GOP|Trump|Biden|Obama|
vote|ballot|primary|caucus|nominee|nomination|
Supreme Court|executive order|impeach|filibuster|debt ceiling|
shutdown|electoral college|swing state|poll|approval rating|
cabinet|attorney general|secretary of state|Speaker|majority leader|
veto|legislation|midterm|runoff|recall|referendum|
RFK|DeSantis|Haley|Ramaswamy|Newsom|Pence|Kamala|Harris|
McConnell|Pelosi|AOC|Schumer|Vance|Vivek|
indictment|classified documents|
NATO|Ukraine|Russia|China.*Taiwan|Israel|Iran|sanction|
TikTok.*ban|government.*ban|Congress.*pass|
federal|POTUS|White House|inaugurat)\b
```

### Crypto

```
(?i)\b(Bitcoin|BTC|Ethereum|ETH|crypto|Solana|SOL|Dogecoin|DOGE|XRP|
token|blockchain|DeFi|altcoin|stablecoin|USDC|USDT|Tether|
Binance|Coinbase|FTX|SBF|halving|mining|NFT|airdrop|
memecoin|Pepe|Shiba|TVL|DEX|CEX|
Bitcoin ETF|Ethereum ETF|spot ETF|
Layer 2|rollup|zkSync|Arbitrum|Polygon|Avalanche|Cardano|ADA|
Ripple|Litecoin|Polkadot|Chainlink|Uniswap)\b
```

### Finance

```
(?i)\b(S&P|S&P 500|NASDAQ|Dow Jones|Russell 2000|stock|
Fed |Federal Reserve|interest rate|rate cut|rate hike|FOMC|
CPI|inflation|GDP|recession|tariff|
IPO|treasury|yield curve|bond|
unemployment|jobs report|nonfarm payroll|non-farm payroll|PCE|PPI|
housing starts|retail sales|consumer confidence|
earnings|revenue|market cap|PE ratio|
merger|acquisition|bankruptcy|credit rating|
oil price|gold price|commodity|forex|
quantitative|balance sheet|FDIC|
trade deficit|budget|fiscal|monetary policy)\b
```

### Classifier Function

```python
def classify_polymarket_domain(title: str) -> str:
    if not title:
        return "Other"
    for pattern, domain in POLYMARKET_DOMAIN_PATTERNS:
        if pattern.search(title):
            return domain
    return "Other"
```

The classifier assigns unmatched Polymarket titles to "Other". Sports, Crypto, and Politics form the main cross-platform comparison. Finance is shown for context in the additional cross-platform results.
