import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import {
  LlamaEngine,
  LlamaState,
  StateListener,
  OpenAiServer,
  ModelInfo,
  AVAILABLE_MODELS,
  findModelById,
  downloadModelsForSelected,
  CPM_SERVER_HOST,
  CPM_SERVER_PORT,
} from 'harmonycpm';

const DEFAULT_SELECTED_MODEL_ID: string = 'minicpm5-2b';

function getSelectableModels(): ModelInfo[] {
  const list: ModelInfo[] = [];
  for (const m of AVAILABLE_MODELS) {
    if (!m.isTts) {
      list.push(m);
    }
  }
  return list;
}

function isModelDownloaded(ctx: common.UIAbilityContext, model: ModelInfo): boolean {
  try {
    const dir = LlamaEngine.modelDirFor(ctx, model);
    if (!fs.accessSync(`${dir}/${model.ggufFileName}`)) {
      return false;
    }
    if (!model.isTextOnly && model.mmprojFileName.length > 0) {
      if (!fs.accessSync(`${dir}/${model.mmprojFileName}`)) {
        return false;
      }
    }
    if (model.layout !== null) {
      if (!fs.accessSync(`${dir}/${model.layout.fileName}`)) {
        return false;
      }
    }
    return true;
  } catch (e) {
    return false;
  }
}

@Entry
@Component
struct Index {
  @State serverStatus: string = 'starting...';
  @State statusKind: string = 'starting'; // 'starting' | 'listening' | 'loading' | 'ready' | 'error'
  @State selectedModelId: string = DEFAULT_SELECTED_MODEL_ID;
  @State loadedModelId: string = '';
  @State downloadedIds: string[] = [];
  @State isDownloading: boolean = false;
  @State isLoadingModel: boolean = false;
  @State downloadProgress: string = '';
  @State log: string = '';

  private readonly models: ModelInfo[] = getSelectableModels();
  private server: OpenAiServer | null = null;
  private engine: LlamaEngine | null = null;
  private loaded: boolean = false;
  private stateListener: StateListener | null = null;

  aboutToAppear(): void {
    void this.boot();
  }

  aboutToDisappear(): void {
    if (this.engine !== null && this.stateListener !== null) {
      this.engine.removeListener(this.stateListener);
      this.stateListener = null;
    }
    if (this.server !== null) {
      void this.server.stop();
      this.server = null;
    }
  }

  private getCtx(): common.UIAbilityContext {
    return getContext(this) as common.UIAbilityContext;
  }

  private append(s: string): void {
    this.log += s + '\n';
    hilogLine(s);
  }

  private refreshDownloaded(ctx: common.UIAbilityContext): void {
    const found: string[] = [];
    for (const m of this.models) {
      if (isModelDownloaded(ctx, m)) {
        found.push(m.id);
      }
    }
    this.downloadedIds = found;
  }

  private isDownloaded(modelId: string): boolean {
    return this.downloadedIds.includes(modelId);
  }

  private statusColor(): string {
    if (this.statusKind === 'ready') {
      return '#1B7F3A';
    }
    if (this.statusKind === 'loading') {
      return '#B26A00';
    }
    if (this.statusKind === 'error') {
      return '#C62828';
    }
    return '#1565C0';
  }

  private findLocalModel(ctx: common.UIAbilityContext): ModelInfo | null {
    // Prefer a text model (MiniCPM5) that is already in the sandbox.
    const order: string[] = ['minicpm5-2b', 'minicpm5-0.9b', 'minicpm5-15b-a2_5b-les'];
    const ids: string[] = order.slice();
    for (const m of this.models) {
      if (!ids.includes(m.id)) {
        ids.push(m.id);
      }
    }
    for (const id of ids) {
      const m = findModelById(id);
      if (m.id !== id || m.isTts) {
        continue;
      }
      if (isModelDownloaded(ctx, m)) {
        return m;
      }
    }
    return null;
  }

  private async selectModel(modelId: string): Promise<void> {
    this.selectedModelId = modelId;
    const ctx = this.getCtx();
    try {
      await LlamaEngine.setSelectedModel(ctx, modelId);
      this.append(`selected model: ${modelId}`);
    } catch (e) {
      this.append(`select model error: ${e}`);
    }
  }

  private async downloadSelected(): Promise<void> {
    if (this.isDownloading) {
      return;
    }
    const ctx = this.getCtx();
    const modelId = this.selectedModelId;
    this.isDownloading = true;
    this.downloadProgress = `Starting download for ${modelId}...`;
    this.append(this.downloadProgress);
    try {
      await LlamaEngine.setSelectedModel(ctx, modelId);
      await downloadModelsForSelected(ctx, (msg: string): void => {
        this.downloadProgress = msg;
      });
      this.refreshDownloaded(ctx);
      this.downloadProgress = `Download complete: ${modelId}`;
      this.append(this.downloadProgress);
    } catch (e) {
      this.downloadProgress = `Download failed: ${e}`;
      this.append(this.downloadProgress);
    } finally {
      this.isDownloading = false;
      this.refreshDownloaded(ctx);
    }
  }

  private async loadModelById(modelId: string): Promise<void> {
    if (this.isLoadingModel || this.engine === null) {
      return;
    }
    const ctx = this.getCtx();
    const model = findModelById(modelId);
    if (model.id !== modelId || model.isTts) {
      this.append(`invalid model: ${modelId}`);
      return;
    }
    if (!isModelDownloaded(ctx, model)) {
      this.append(`model files missing for ${model.id}; download first`);
      return;
    }
    this.isLoadingModel = true;
    this.loaded = false;
    this.statusKind = 'loading';
    this.serverStatus = `model loading: ${model.id} (${CPM_SERVER_HOST}:${CPM_SERVER_PORT})`;
    this.append(`loading ${model.id} ...`);
    try {
      await LlamaEngine.setSelectedModel(ctx, model.id);
      const dir = LlamaEngine.modelDirFor(ctx, model);
      const mmproj = model.isTextOnly ? null : `${dir}/${model.mmprojFileName}`;
      await this.engine.loadModel(`${dir}/${model.ggufFileName}`, mmproj, model.moeSlotBank, model.noExtraBufts);
      this.loaded = true;
      this.loadedModelId = model.id;
      if (this.server !== null) {
        this.server.setModelId(model.id);
      }
      this.statusKind = 'ready';
      this.serverStatus = `ready: ${model.id} on ${CPM_SERVER_HOST}:${CPM_SERVER_PORT}`;
      this.append(this.serverStatus);
    } catch (e) {
      this.loaded = false;
      this.statusKind = 'error';
      this.serverStatus = `error loading ${model.id}: ${e}`;
      this.append(this.serverStatus);
    } finally {
      this.isLoadingModel = false;
    }
  }

  private async boot(): Promise<void> {
    const ctx = this.getCtx();
    try {
      this.refreshDownloaded(ctx);
      const engine = LlamaEngine.getInstance(ctx);
      this.engine = engine;
      const listener: StateListener = (s: LlamaState): void => {
        if (s.name === 'LoadingModel') {
          this.statusKind = 'loading';
          this.serverStatus = `model loading (${CPM_SERVER_HOST}:${CPM_SERVER_PORT})`;
        } else if (s.name === 'Error') {
          this.statusKind = 'error';
          this.serverStatus = `error: ${s.errorMessage ?? 'unknown'}`;
        }
      };
      this.stateListener = listener;
      engine.addListener(listener);

      const server = new OpenAiServer(engine, CPM_SERVER_PORT);
      server.setReadyCheck((): boolean => this.loaded);
      await server.start();
      this.server = server;
      this.statusKind = 'listening';
      this.serverStatus = `listening on ${CPM_SERVER_HOST}:${CPM_SERVER_PORT} (no model)`;
      this.append(`server listening on ${CPM_SERVER_HOST}:${CPM_SERVER_PORT}`);

      const localModel = this.findLocalModel(ctx);
      if (localModel === null) {
        await LlamaEngine.setSelectedModel(ctx, this.selectedModelId);
        this.append(`no GGUF found under ${LlamaEngine.modelDir(ctx)}/<model-id>/`);
        return;
      }
      this.selectedModelId = localModel.id;
      await this.loadModelById(localModel.id);
    } catch (e) {
      this.statusKind = 'error';
      this.serverStatus = `error: ${e}`;
      this.append(this.serverStatus);
    }
  }

  build() {
    Column({ space: 10 }) {
      Text('harmonyCPM Demo')
        .fontSize(22)
        .fontWeight(FontWeight.Bold)

      Column({ space: 4 }) {
        Text(`Endpoint: http://${CPM_SERVER_HOST}:${CPM_SERVER_PORT}`)
          .fontSize(13)
          .fontColor('#333333')
        Text(`Status: ${this.serverStatus}`)
          .fontSize(14)
          .fontWeight(FontWeight.Medium)
          .fontColor(this.statusColor())
        if (this.loadedModelId.length > 0) {
          Text(`Loaded model: ${this.loadedModelId}`)
            .fontSize(12)
            .fontColor('#555555')
        }
      }
      .width('100%')
      .padding(10)
      .backgroundColor('#F4F6F8')
      .borderRadius(8)
      .alignItems(HorizontalAlign.Start)

      Text('Select Model')
        .fontSize(15)
        .fontWeight(FontWeight.Medium)

      List({ space: 6 }) {
        ForEach(this.models, (m: ModelInfo) => {
          ListItem() {
            Row() {
              Column({ space: 2 }) {
                Text(m.displayName)
                  .fontSize(14)
                  .fontWeight(this.selectedModelId === m.id ? FontWeight.Bold : FontWeight.Normal)
                Text(m.id)
                  .fontSize(11)
                  .fontColor('#666666')
              }
              .alignItems(HorizontalAlign.Start)
              .layoutWeight(1)

              Text(this.isDownloaded(m.id) ? 'Downloaded' : 'Not downloaded')
                .fontSize(11)
                .fontColor(this.isDownloaded(m.id) ? '#1B7F3A' : '#888888')
                .margin({ right: 8 })

              Text(this.selectedModelId === m.id ? '●' : '○')
                .fontSize(16)
                .fontColor(this.selectedModelId === m.id ? '#1565C0' : '#999999')
            }
            .width('100%')
            .padding({ left: 10, right: 10, top: 8, bottom: 8 })
            .backgroundColor(this.selectedModelId === m.id ? '#E3F2FD' : '#FAFAFA')
            .borderRadius(6)
            .onClick(() => {
              void this.selectModel(m.id);
            })
          }
        }, (m: ModelInfo): string => m.id)
      }
      .width('100%')
      .height(210)

      Row({ space: 10 }) {
        Button(this.isDownloading ? 'Downloading...' : 'Download Selected')
          .enabled(!this.isDownloading && !this.isLoadingModel)
          .layoutWeight(1)
          .onClick(() => {
            void this.downloadSelected();
          })

        Button(this.isLoadingModel ? 'Loading...' : 'Load Selected')
          .enabled(!this.isDownloading && !this.isLoadingModel && this.isDownloaded(this.selectedModelId))
          .layoutWeight(1)
          .onClick(() => {
            void this.loadModelById(this.selectedModelId);
          })
      }
      .width('100%')

      if (this.downloadProgress.length > 0) {
        Text(this.downloadProgress)
          .fontSize(12)
          .fontColor('#1565C0')
          .width('100%')
      }

      Text('Logs')
        .fontSize(15)
        .fontWeight(FontWeight.Medium)

      Scroll() {
        Text(this.log.length > 0 ? this.log : '(no logs yet)')
          .fontSize(11)
          .fontColor('#555555')
          .width('100%')
      }
      .width('100%')
      .layoutWeight(1)
      .padding(8)
      .backgroundColor('#F7F7F7')
      .borderRadius(6)
      .align(Alignment.TopStart)
    }
    .width('100%')
    .height('100%')
    .padding(16)
    .alignItems(HorizontalAlign.Start)
  }
}

function hilogLine(s: string): void {
  console.info(`[harmonyCPM demo] ${s}`);
}
