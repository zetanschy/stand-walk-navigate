from pxr import Usd, Sdf

# Open your file
stage = Usd.Stage.Open("hybripedv5.usd")

# Old path: nested /hybriped/hybriped
nested_prim = stage.GetPrimAtPath("/hybriped/hybriped")

# Move it to root as /hybriped_clean
if nested_prim.IsValid():
    stage.DefinePrim("/hybriped_clean", nested_prim.GetTypeName())
    stage.GetPrimAtPath("/hybriped_clean").GetReferences().AddReference("hybripedv5.usd", "/hybriped/hybriped")

# Save new stage
stage.GetRootLayer().Export("hybriped_clean.usd")
