# ----------------------------------------------
# 1) MASTER COLOR MAP: color name -> hex code
# ----------------------------------------------
color_map = {
    # ----- colors_4 -----
    "red": "#FF0000",  # Bright red. Basic in small sets. Replaced in bigger sets by more specific reds.
    "green": "#00FF00",  # Pure green. Replaced in bigger sets by 'lime' etc.
    "blue": "#0000FF",  # Pure blue. Often replaced by 'navy' or 'royal blue' in bigger sets.
    "yellow": "#FFFF00",  # Pure yellow. Avoided in large sets due to overlap with 'gold', 'saffron', etc.
    # ----- colors_9 (adds pink, purple, orange, cyan, black, white) -----
    "pink": "#ff8599",  # Clearly pink. Lighter than 'purple' in a 9-color set.
    "purple": "#800080",  # Dark bluish-purple, no confusion with 'pink'.
    "orange": "#FFA500",  # Classic orange hue. Distinct from red or yellow.
    "cyan": "#00FFFF",  # Between green and blue, but not close to either pure green or pure blue in small sets.
    "black": "#000000",  # Darkest color, unique in small sets.
    "white": "#FFFFFF",  # Lightest color, unique in small sets.
    # ----- colors_16 (includes lime, navy, magenta, indigo, teal, brown, grey, sky blue, olive, maroon, silver) -----
    "lime": "#00FF00",  # Neon green; not to be confused with 'green' (#00FF00 was reused for bigger sets).
    "navy": "#000080",  # Very dark blue. Distinct from 'sky blue' (#87CEEB) or 'royal blue' (#4169E1).
    "magenta": "#FF00FF",  # Vivid pinkish-purple, distinct from 'hot pink' (#FF69B4).
    "indigo": "#4B0082",  # Deep purplish-blue, distinct from 'navy' (less purple).
    "teal": "#008080",  # Greenish-blue, distinct from 'lime' or 'navy'.
    "brown": "#A52A2A",  # Reddish-brown, distinct from 'maroon' or 'rust'.
    "grey": "#808080",  # Neutral mid-grey. Distinct from 'silver' (#C0C0C0) or 'charcoal' (#36454F).
    "sky blue": "#87CEEB",  # Light, fresh blue, not confused with 'navy'.
    "olive": "#808000",  # Muted yellow-green, distinct from 'lime' (much brighter).
    "maroon": "#800000",  # Dark red, distinct from 'brown' (#A52A2A).
    "silver": "#C0C0C0",  # Light metallic grey, distinct from 'grey' (#808080).
    # ----- colors_16 also uses 'yellow' (#FFFF00) from above -----
    # ----- colors_25 (adds aquamarine, lavender, crimson, khaki, beige, coral, orchid, chartreuse, saffron,
    #                  chocolate, charcoal, ivory, hot pink, gold) -----
    "aquamarine": "#7FFFD4",  # Pale greenish-blue, lighter than 'teal'.
    "lavender": "#E6E6FA",  # Pale purple, distinct from 'orchid' (deeper).
    "crimson": "#DC143C",  # Bold red, lighter than 'maroon' (#800000).
    "khaki": "#F0E68C",  # Light yellow-brown, distinct from 'beige' (#F5F5DC).
    "beige": "#F5F5DC",  # Pale cream, distinct from 'khaki' (#F0E68C).
    "coral": "#FF7F50",  # Orangey-pink, distinct from 'orange' (#FFA500).
    "orchid": "#DA70D6",  # Light purple, distinct from 'lavender' (#E6E6FA).
    "chartreuse": "#7FFF00",  # Bright yellow-green, distinct from 'lime' (#00FF00).
    "saffron": "#F4C430",  # Golden-yellow, distinct from 'gold' (#FFD700).
    "chocolate": "#D2691E",  # Medium brown, distinct from 'brown' (#A52A2A).
    "charcoal": "#36454F",  # Dark greyish-blue, distinct from 'grey' (#808080).
    "ivory": "#FFFFF0",  # Almost white, distinct from 'white' (#FFFFFF).
    "hot pink": "#FF69B4",  # Vibrant pink, distinct from 'magenta' (#FF00FF).
    "gold": "#FFD700",  # Metallic yellow, distinct from 'saffron' (#F4C430).
    # ----- colors_36 (adds denim, copper, scarlet, periwinkle, mulberry,
    #                  sea green, jade, lapis lazuli, rust, royal blue, mustard) -----
    "denim": "#1560BD",  # Medium blue, distinct from 'navy' (#000080) or 'royal blue' (#4169E1).
    "copper": "#B87333",  # Metallic brown-orange, distinct from 'chocolate' (#D2691E).
    "scarlet": "#FF2400",  # Vivid red, distinct from 'crimson' (#DC143C).
    "periwinkle": "#CCCCFF",  # Pale bluish-purple, distinct from 'lavender' (#E6E6FA).
    "mulberry": "#C54B8C",  # Deep pinkish-purple, distinct from 'magenta' (#FF00FF).
    "sea green": "#2E8B57",  # Medium green, distinct from 'teal' (#008080).
    "jade": "#00A86B",  # Deep green, distinct from 'sea green' (#2E8B57).
    "lapis lazuli": "#26619C",  # Rich medium blue, distinct from 'denim' (#1560BD).
    "rust": "#B7410E",  # Reddish-brown, distinct from 'brown' (#A52A2A).
    "royal blue": "#4169E1",  # Bright saturated blue, distinct from 'navy' (#000080).
    "mustard": "#FFDB58",  # Yellowish-brown, distinct from 'saffron' (#F4C430).
    # ----- colors_49 (13 new additions: sepia, terracotta, mahogany, kelly green, spring green,
    #                  carmine, gainsboro, plum, forest green, dark cyan, pistachio,
    #                  electric blue, apricot) -----
    "sepia": "#704214",  # Dark brownish, distinct from 'chocolate' (#D2691E).
    "terracotta": "#E2725B",  # Reddish clay, distinct from 'rust' (#B7410E).
    "mahogany": "#C04000",  # Red-brown, distinct from 'maroon' (#800000).
    "kelly green": "#4CBB17",  # Vivid green, distinct from 'lime' (#00FF00).
    "spring green": "#00FF7F",  # Bright green-cyan, distinct from 'aquamarine' (#7FFFD4).
    "carmine": "#960018",  # Dark, vivid red, distinct from 'scarlet' (#FF2400).
    "gainsboro": "#DCDCDC",  # Very light grey, distinct from 'silver' (#C0C0C0).
    "plum": "#DDA0DD",  # Light purple, distinct from 'lavender' (#E6E6FA).
    "forest green": "#228B22",  # Dark green, distinct from 'jade' (#00A86B).
    "dark cyan": "#008B8B",  # Deep cyan, distinct from 'teal' (#008080).
    "pistachio": "#93C572",  # Soft green, distinct from 'lime' (#00FF00).
    "electric blue": "#7DF9FF",  # Extremely bright cyan, distinct from 'sky blue' (#87CEEB).
    "apricot": "#FBCEB1",  # Light orange-pink, distinct from 'coral' (#FF7F50).
    # ----- colors_64 (15 more: sienna, vermilion, cerulean, amethyst, mauve, viridian,
    #                  sand, mint, arctic lime, xanadu, smoky topaz, ultramarine,
    #                  pumpkin, lapis, peach) -----
    "sienna": "#882D17",  # Dark reddish-brown, distinct from 'mahogany' (#C04000).
    "vermilion": "#E34234",  # Bright red-orange, distinct from 'scarlet' (#FF2400).
    "cerulean": "#007BA7",  # Vibrant blue, distinct from 'lapis lazuli' (#26619C).
    "amethyst": "#9966CC",  # Medium purple, distinct from 'orchid' (#DA70D6).
    "mauve": "#E0B0FF",  # Pale purple, distinct from 'lavender' (#E6E6FA).
    "viridian": "#40826D",  # Dark greenish-blue, distinct from 'teal' (#008080).
    "sand": "#C2B280",  # Tan hue, distinct from 'khaki' (#F0E68C).
    "mint": "#98FF98",  # Light green, distinct from 'lime' (#00FF00).
    "arctic lime": "#D0FF14",  # Neon yellow-green, distinct from 'chartreuse' (#7FFF00).
    "xanadu": "#738678",  # Grey-green, distinct from 'grey' (#808080).
    "smoky topaz": "#933D41",  # Dusky red-brown, distinct from 'mahogany' (#C04000).
    "ultramarine": "#3F00FF",  # Very deep purplish-blue, distinct from 'indigo' (#4B0082).
    "pumpkin": "#FF7518",  # Strong orange, distinct from 'coral' (#FF7F50).
    "lapis": "#26619C",  # Same hue as 'lapis lazuli' if you prefer simpler naming. Avoid duplicates.
    "peach": "#FFE5B4",  # Light orange-pink, distinct from 'apricot' (#FBCEB1).
}

# ----------------------------------------------
# 2) COLOR SETS (as sets of strings, with annotations)
# ----------------------------------------------
colors_4 = {
    "red",  # Bright red distinct from green/blue/yellow in 4-color usage.
    "green",  # Pure green distinct from red/blue/yellow in 4-color usage.
    "blue",  # Pure blue distinct from red/green/yellow in 4-color usage.
    "yellow",  # Pure yellow distinct from red/green/blue in 4-color usage.
}

colors_9 = {
    "red",  # Could be near orange but is more red in 9-color usage.
    "green",  # Distinct from cyan, orange in 9-color usage.
    "blue",  # Closest might be purple, but no red component here.
    "pink",  # Lighter than purple in 9-color usage.
    "purple",  # Darker, more bluish than pink in 9-color usage.
    "orange",  # More yellowish than red; distinct hue in 9-color usage.
    "cyan",  # In-between green & blue but not close to pure green/blue.
    "black",  # Unique darkest color in 9-color usage.
    "white",  # Unique lightest color in 9-color usage.
}

colors_16 = {
    "red",  # Lighter/brighter than maroon.
    "lime",  # Neon green, distinct from olive in 16-color usage.
    "navy",  # Very dark blue, not like sky blue.
    "magenta",  # Pinkish-purple; stands alone in 16-color usage.
    "orange",  # No other warm hue except red, which differs greatly.
    "indigo",  # Deep purplish-blue, distinct from navy.
    "teal",  # Greenish-blue, distinct from lime/navy.
    "brown",  # Dark reddish-brown, distinct from maroon.
    "grey",  # Neutral grey, no direct conflict.
    "black",  # Unique darkest color.
    "white",  # Unique lightest color.
    "sky blue",  # Light bright blue, distinct from navy.
    "olive",  # Muted yellow-green, not lime.
    "maroon",  # Dark red, distinct from brown/red.
    "silver",  # Metallic grey, distinct from grey (#808080).
    "yellow",  # Pure bright yellow, no gold here to avoid confusion.
}

colors_25 = {
    "lime",  # Neon green, distinct from olive/chartreuse.
    "navy",  # Dark blue, not sky blue or royal blue.
    "magenta",  # Stands out; no synonyms here in 25-color usage.
    "teal",  # Green-blue, distinct from aquamarine (lighter).
    "brown",  # Reddish-brown, distinct from chocolate (warmer).
    "grey",  # Neutral mid-grey, distinct from charcoal/silver.
    "sky blue",  # Light fresh blue, not navy/aquamarine.
    "olive",  # Dull green-yellow, not lime.
    "maroon",  # Deep red, distinct from crimson (lighter).
    "aquamarine",  # Pale greenish-blue, distinct from teal (darker).
    "lavender",  # Pale purple, distinct from orchid (deeper).
    "crimson",  # Bold red, distinct from maroon (darker).
    "khaki",  # Light yellow-brown, distinct from beige.
    "beige",  # Pale cream, distinct from khaki.
    "coral",  # Orangey-pink, no direct conflict in 25-color usage.
    "orchid",  # Light purple, distinct from lavender/magenta.
    "chartreuse",  # Very bright yellow-green, not lime.
    "silver",  # Metallic grey, distinct from grey.
    "saffron",  # Golden-yellow, distinct from gold.
    "chocolate",  # Medium brown, distinct from brown (darker).
    "charcoal",  # Dark greyish-blue, distinct from grey.
    "indigo",  # Deep purplish-blue, distinct from navy.
    "ivory",  # Almost white, distinct from white.
    "hot pink",  # Vibrant pink, distinct from magenta.
    "gold",  # Metallic yellow, distinct from saffron.
}

colors_36 = {
    "lime",
    "navy",
    "magenta",
    "teal",
    "brown",
    "grey",
    "sky blue",
    "olive",
    "maroon",
    "aquamarine",
    "lavender",
    "crimson",
    "khaki",
    "beige",
    "coral",
    "orchid",
    "chartreuse",
    "silver",
    "saffron",
    "chocolate",
    "charcoal",
    "indigo",
    "ivory",
    "hot pink",
    "gold",
    # 11 new for 36-color usage:
    "denim",  # Medium blue, distinct from navy/royal blue.
    "copper",  # Metallic brown-orange, distinct from chocolate.
    "scarlet",  # Vivid red, distinct from crimson.
    "periwinkle",  # Pale bluish-purple, distinct from lavender.
    "mulberry",  # Deep pinkish-purple, distinct from magenta.
    "sea green",  # Medium green, distinct from teal/lime.
    "jade",  # Deep green, distinct from sea green.
    "lapis lazuli",  # Rich medium blue, distinct from denim/navy.
    "rust",  # Reddish-brown, distinct from brown.
    "royal blue",  # Bright saturated blue, distinct from navy.
    "mustard",  # Yellow-brown, distinct from saffron.
}

colors_49 = {
    # the 36 above
    "lime",
    "navy",
    "magenta",
    "teal",
    "brown",
    "grey",
    "sky blue",
    "olive",
    "maroon",
    "aquamarine",
    "lavender",
    "crimson",
    "khaki",
    "beige",
    "coral",
    "orchid",
    "chartreuse",
    "silver",
    "saffron",
    "chocolate",
    "charcoal",
    "indigo",
    "ivory",
    "hot pink",
    "gold",
    "denim",
    "copper",
    "scarlet",
    "periwinkle",
    "mulberry",
    "sea green",
    "jade",
    "lapis lazuli",
    "rust",
    "royal blue",
    "mustard",
    # 13 new for 49-color usage:
    "sepia",  # Dark brownish, distinct from chocolate or brown.
    "terracotta",  # Reddish clay, distinct from coral/rust.
    "mahogany",  # Red-brown, distinct from maroon/rust.
    "kelly green",  # Vivid green, distinct from lime.
    "spring green",  # Bright green-cyan, distinct from aquamarine.
    "carmine",  # Dark vivid red, distinct from scarlet.
    "gainsboro",  # Very light grey, distinct from silver.
    "plum",  # Light purple, distinct from lavender.
    "forest green",  # Dark green, distinct from jade.
    "dark cyan",  # Deep cyan, distinct from teal.
    "pistachio",  # Soft green, distinct from lime/chartreuse.
    "electric blue",  # Extremely bright cyan, distinct from sky blue.
    "apricot",  # Light orange-pink, distinct from coral.
}

colors_64 = {
    # the 49 above
    "lime",
    "navy",
    "magenta",
    "teal",
    "brown",
    "grey",
    "sky blue",
    "olive",
    "maroon",
    "aquamarine",
    "lavender",
    "crimson",
    "khaki",
    "beige",
    "coral",
    "orchid",
    "chartreuse",
    "silver",
    "saffron",
    "chocolate",
    "charcoal",
    "indigo",
    "ivory",
    "hot pink",
    "gold",
    "denim",
    "copper",
    "scarlet",
    "periwinkle",
    "mulberry",
    "sea green",
    "jade",
    "lapis lazuli",
    "rust",
    "royal blue",
    "mustard",
    "sepia",
    "terracotta",
    "mahogany",
    "kelly green",
    "spring green",
    "carmine",
    "gainsboro",
    "plum",
    "forest green",
    "dark cyan",
    "pistachio",
    "electric blue",
    "apricot",
    # 15 new for 64-color usage:
    "sienna",  # Dark reddish-brown, distinct from mahogany.
    "vermilion",  # Bright red-orange, distinct from scarlet.
    "cerulean",  # Vibrant blue, distinct from lapis lazuli.
    "amethyst",  # Medium purple, distinct from orchid.
    "mauve",  # Pale purple, distinct from lavender.
    "viridian",  # Dark greenish-blue, distinct from teal.
    "sand",  # Tan hue, distinct from khaki.
    "mint",  # Light green, distinct from lime.
    "arctic lime",  # Neon yellow-green, distinct from chartreuse.
    "xanadu",  # Grey-green, distinct from grey/teal.
    "smoky topaz",  # Dusky red-brown, distinct from mahogany.
    "ultramarine",  # Deep purplish-blue, distinct from indigo.
    "pumpkin",  # Strong orange, distinct from coral.
    "lapis",  # Alternate name for lapis lazuli (avoid duplicates).
    "peach",  # Light orange-pink, distinct from apricot.
}

# ----------------------------------------------
# 3) Optional: dictionary of sets by size
# ----------------------------------------------
color_dict = {
    4: colors_4,
    9: colors_9,
    16: colors_16,
    25: colors_25,
    36: colors_36,
    49: colors_49,
    64: colors_64,
}
