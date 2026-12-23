// Included inside FSelection: this mode records anchors, never pretend a preview fleet exists.
void BuildSiteFields(const TSharedRef<SVerticalBox>& Box)
{
    const FString Title = Scene == TEXT("citysample")
        ? FString::Printf(TEXT("按点位自动采集 · %s · %s"), SiteScaleTest ? TEXT("规模测试 7–10") : TEXT("常规 3–6"), *SiteBudgetText)
        : FString::Printf(TEXT("点位组 · %s · 仅保存"), *Scene);
    Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(
        Title + TEXT("\n右键转向，WASD/QE 移动。P 锁定出生 XYZ 和朝向，然后点击一个静态地标。无需指定机数、队形或到达点。")))];
    Box->AddSlot().AutoHeight()[Button(TEXT("记录出生中心和朝向 / P"), [this]() { CaptureCameraSpawn(); })];
    Box->AddSlot().AutoHeight()[Button(TEXT("点击所选目标表面 / 2"), [this]() { Tool = 2; })];
    Box->AddSlot().AutoHeight().Padding(3)[SNew(STextBlock).AutoWrapText(true).Text(FText::FromString(TEXT("地标名称（英文，可选） / F2\n点击地标后可修改，例如 blue mailbox。输入框内 Enter 只结束编辑，不保存点位。")))];
    Box->AddSlot().AutoHeight().Padding(3)[SAssignNew(NameBox, SEditableTextBox)
        .IsEnabled_Lambda([this]() { return LandmarkHit.IsValid(); }).SelectAllTextWhenFocused(true).ClearKeyboardFocusOnCommit(true)
        .Text(FText::FromString(Name)).OnTextChanged_Lambda([this](const FText& T) {
            if (Name.Equals(T.ToString())) return;
            Name = T.ToString(); Changed(ValidLandmarkName(Name) ? TEXT("已更新本地标的指令名，尚未保存点位。") : SiteNameError()); })];
    Box->AddSlot().AutoHeight().Padding(4)[SNew(STextBlock).AutoWrapText(true).Text_Lambda([this]() {
        const FString Origin = SpawnHit.IsValid() ? FString::Printf(TEXT("NED (%.2f, %.2f, %.2f), %.1f°"), Center().X, Center().Y, Center().Z, Heading) : TEXT("尚未记录");
        const FString Target = LandmarkHit.IsValid() ? (ValidLandmarkName(Name) ? Name.TrimStartAndEnd() : FString(TEXT("（名称无效）"))) +
            TEXT("\nUE Actor：") + LandmarkHit->GetStringField(TEXT("actor_name")) : TEXT("尚未选择");
        return FText::FromString(Origin + TEXT("\n已选地标：") + Target + TEXT("\n") + Message); })];
    Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("仅保存本组并退出（不飞） / Enter"), [this]() { RequestSiteSave(false); })];
    if (Scene == TEXT("citysample"))
        Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("保存并开始本组仿真采集"), [this]() { RequestSiteSave(true); })];
    Box->AddSlot().AutoHeight().Padding(3)[Button(TEXT("取消 / Esc"), [this]() { Cancel(); })];
}

static const TCHAR* SiteNameError()
{
    return TEXT("地标名须含英文字母，长度 1–60；可用空格、数字、连字符、撇号和括号。");
}

// The web UI proposes a label for one observed revision. UE alone edits the
// selection; a later click/keystroke changes Revision and cannot inherit the request.
bool ApplyPendingSiteName()
{
    if (Finished || SavePending || State != TEXT("editing") || !LandmarkHit.IsValid()) return false;
    const FString Path = FPaths::Combine(FPaths::GetPath(Output), FString::Printf(TEXT("landmark-name-%d.json"), Revision));
    FObject Edit; FString Schema, Owner, Component, Label; int32 Expected, Item;
    if (!FPaths::FileExists(Path) || !ReadObjectFile(Path, Edit, 16384) ||
        !Edit->TryGetStringField(TEXT("schema"), Schema) || Schema != TEXT("site-landmark-name-v1") ||
        !Edit->TryGetStringField(TEXT("session_id"), Owner) || !Owner.Equals(Session) ||
        !Edit->TryGetNumberField(TEXT("revision"), Expected) || Expected != Revision ||
        !Edit->TryGetStringField(TEXT("component_path"), Component) || !Component.Equals(LandmarkHit->GetStringField(TEXT("component_path"))) ||
        !Edit->TryGetNumberField(TEXT("hit_item"), Item) || Item != LandmarkHit->GetIntegerField(TEXT("hit_item")) ||
        !Edit->TryGetStringField(TEXT("name_en"), Label) || !ValidLandmarkName(Label)) return false;
    AppliedNameRevision = Revision;
    SetNameText(Label.TrimStartAndEnd());
    Changed(TEXT("已应用控制台设置的地标名。请核对后再保存点位。"));
    return true;
}

void RequestSiteSave(bool Start)
{
    if (Finished || SavePending || !SiteMode) return;
    if (ApplyPendingSiteName()) return; // A save click is not consent to a just-arrived edit.
    if (!ValidLandmarkName(Name)) { Message=SiteNameError(); Write(); return; }
    RefreshStreaming();
    if (!SpawnHit.IsValid() || !LandmarkHit.IsValid() || !Streaming.IsValid() || !Streaming->IsStreamingCompleted())
    { Message = TEXT("请先完成加载、记录出生点与朝向、点击一个静态目标。"); Write(); return; }
    FObject A, B;
    // ReferenceCurrent may rebind its support argument after a FastGeo re-index.
    // Keep the P-click immutable even if a later landmark/population check fails.
    FObject SupportProbe = SpawnHit;
    if (!ReferenceCurrent(SupportProbe, true, A) || !ReferenceCurrent(LandmarkHit, false, B))
    { Changed(TEXT("出生支撑面或所选目标已改变，请重新核对。")); return; }
    // Only Big City has the Mass parked-vehicle inventory used by its batch runner.
    FObject Population;
    if (Scene == TEXT("citysample"))
    {
        Population = ReadScenePopulation(World.Get(), Ue(Center()), 100. * Scale());
        if (!Population->GetBoolField(TEXT("pass"))) { Changed(TEXT("点位场景人车证据不完整，未保存。")); return; }
    }
    auto Checks = Object(); Checks->SetObjectField(TEXT("spawn"), A); Checks->SetObjectField(TEXT("landmark"), B);
    Preflight = Object(); Preflight->SetStringField(TEXT("schema"), TEXT("site-anchor-check-v1"));
    Preflight->SetObjectField(TEXT("identity_checks"), Checks);
    if (Population.IsValid()) Preflight->SetObjectField(TEXT("scene_population"), Population);
    Preflight->SetBoolField(TEXT("streaming_complete"), true); Preflight->SetBoolField(TEXT("flight_verified"), false);
    Preflight->SetBoolField(TEXT("pass"), true); State = TEXT("ready");
    RequestSaveVariant(true, Start ? TEXT("site_start") : TEXT("site_save"));
}
