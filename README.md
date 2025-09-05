# Sistema de Detecção e Rastreamento de Pessoas em Vídeos

Este projeto implementa um sistema de **detecção e rastreamento de pessoas** em vídeos utilizando **YOLOv8** e **ByteTrack**. O sistema processa vídeos, identifica pessoas em cada frame, desenha bounding boxes com informações de confiança e gera estatísticas detalhadas sobre as detecções.

## 🎯 Funcionalidades

- **Detecção de pessoas em vídeos** usando YOLOv8 (nano, small ou medium)
- **Rastreamento por ByteTrack** para acompanhar objetos entre frames
- **Processamento em batch** para melhor performance
- **Visualização em tempo real** das detecções com bounding boxes
- **Configuração de confiança mínima** para filtrar detecções
- **Geração de vídeo processado** com anotações visuais
- **Exportação de dados** em múltiplos formatos (CSV, JSON, Parquet)
- **Análise estatística completa** com gráficos e métricas
- **Heatmap de presença** mostrando áreas de maior concentração
- **Otimização para GPU/CPU** com fallback automático

## 🛠️ Tecnologias Utilizadas

### Principais
- **Python 3.7+**
- **YOLOv8 (Ultralytics)** - Detecção de objetos estado-da-arte
- **OpenCV** - Processamento de imagens e vídeos
- **PyTorch** - Framework de deep learning
- **NumPy** - Computação numérica
- **Pandas** - Análise e manipulação de dados

### Visualização e Análise
- **Matplotlib** - Criação de gráficos
- **Seaborn** - Visualizações estatísticas avançadas
- **IPython** - Interface interativa para notebooks

### Rastreamento
- **ByteTrack** - Algoritmo de rastreamento multi-objeto

## 📋 Requisitos

```bash
pip install ultralytics
pip install opencv-python
pip install torch torchvision
pip install pandas numpy
pip install matplotlib seaborn
pip install pyarrow  # para exportação Parquet
```

## 🚀 Como Usar

1. **Configuração inicial:**
```python
# Configurações principais
MODEL_PATH = "yolov8n.pt"  # ou yolov8s.pt, yolov8m.pt
TARGET_CLASS = "person"
CONF_THRESHOLD = 0.2
SHOW_EVERY_N = 2  # processar a cada 2 frames
```

2. **Executar detecção:**
```python
video_path = "seu_video.mp4"
stats_df, avg_conf = detect_and_track_frames(
    video_path, 
    device="cuda:0",  # ou "cpu"
    show_every_n=2,
    save_video=True
)
```

3. **Visualizar estatísticas:**
```python
plot_statistics(stats_df, avg_conf)
```

4. **Exportar dados:**
```python
export_data(stats_df, avg_conf)
```

## 📊 Saídas do Sistema

### Visualizações
- **Gráfico temporal:** Número de pessoas por frame
- **Histograma:** Distribuição de confiança das detecções
- **Heatmap:** Áreas de maior concentração de pessoas
- **Linha temporal:** Confiança média por frame

### Dados Exportados
- `people_detection_stats.csv` - Dados tabulares
- `people_detection_stats.json` - Formato JSON
- `people_detection_stats.parquet` - Formato otimizado
- `output_rua_with_boxes.mp4` - Vídeo processado com anotações

### Métricas
- Total de detecções
- Confiança média geral
- Estatísticas por frame
- Coordenadas dos bounding boxes

## 🎨 Para Que Serve

### Aplicações Práticas
- **Monitoramento de segurança** em espaços públicos
- **Análise de fluxo de pessoas** em estabelecimentos
- **Controle de lotação** em eventos e ambientes
- **Estudos comportamentais** e de mobilidade urbana
- **Sistemas de contagem automática** para retail
- **Análise de tráfego pedonal** para planejamento urbano

### Casos de Uso
- Shopping centers e lojas
- Estações de transporte público
- Eventos e festivais
- Câmeras de segurança
- Pesquisas acadêmicas
- Sistemas de automação predial

## 🔧 Melhorias Sugeridas

### Performance e Escalabilidade
- [ ] **Implementar processamento multi-threading** para vídeos grandes
- [ ] **Cache de modelos** para evitar recarregamento
- [ ] **Processamento distribuído** com Ray ou Dask
- [ ] **Otimização de memória** para vídeos longos
- [ ] **Suporte a streaming** em tempo real

### Funcionalidades Avançadas
- [ ] **Detecção de múltiplas classes** (carros, bicicletas, etc.)
- [ ] **Análise de trajetórias** e padrões de movimento
- [ ] **Detecção de eventos** (aglomerações, quedas)
- [ ] **Interface web** com Flask/FastAPI
- [ ] **API REST** para integração com outros sistemas
- [ ] **Dashboard interativo** com Streamlit ou Dash

### Qualidade e Robustez
- [ ] **Validação de entrada** mais robusta
- [ ] **Tratamento de erros** aprimorado
- [ ] **Logging estruturado** para debugging
- [ ] **Testes unitários** e de integração
- [ ] **Configuração via arquivo** (YAML/JSON)
- [ ] **Documentação da API** com docstrings

### Análise e Visualização
- [ ] **Métricas avançadas** (velocidade, direção, tempo de permanência)
- [ ] **Alertas automáticos** para situações específicas
- [ ] **Comparação entre vídeos** diferentes
- [ ] **Exportação para Power BI/Tableau**
- [ ] **Relatórios automáticos** em PDF
- [ ] **Integração com banco de dados**

### Deployment e Produção
- [ ] **Containerização** com Docker
- [ ] **Deploy em nuvem** (AWS, GCP, Azure)
- [ ] **CI/CD pipeline** com GitHub Actions
- [ ] **Monitoramento de performance**
- [ ] **Escalabilidade horizontal**
- [ ] **Backup automático** de resultados

Este projeto demonstra experiência sólida em:

✅ **Python avançado** com estruturas de dados complexas  
✅ **Visão Computacional** aplicada a problemas reais  
✅ **YOLOv8 e PyTorch** para detecção de objetos  
✅ **OpenCV** para processamento de imagens/vídeos  
✅ **Pipelines de ML** com preprocessamento e pós-processamento  
✅ **Documentação técnica** e código bem estruturado  
✅ **Otimização de performance** com processamento em batch  

**Diferenciais técnicos:**
- Implementação de rastreamento multi-objeto
- Sistema robusto de exportação de dados
- Análise estatística e visualização avançada
- Tratamento de hardware (GPU/CPU) com fallback automático

---

**Desenvolvido para demonstrar competências em Visão Computacional e desenvolvimento de soluções de IA aplicadas.**
