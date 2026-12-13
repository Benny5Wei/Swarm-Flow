using UnrealBuildTool;
using System.IO;

public class ManualSceneSelection : ModuleRules
{
    public ManualSceneSelection(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        bEnableExceptions = true;
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "InputCore", "Slate", "SlateCore",
            "Json", "JsonUtilities", "AirSim", "PhysicsCore", "MassEntity", "MassCore", "MeshConversion", "MeshDescription", "StaticMeshDescription"
        });
        PrivateIncludePaths.Add(GetModuleDirectory("AirSim"));
    }
}
