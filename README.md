# 🎯 Sistema de Detecção de Pessoas com YOLOv8

Sistema completo e profissional de **detecção de pessoas em vídeos** utilizando **YOLOv8** com análises estatísticas avançadas e relatórios detalhados.

## 📋 Funcionalidades Principais

### 🔍 Detecção Inteligente
- **Detecção de pessoas em tempo real** com YOLOv8 (nano/small/medium)
- **Processamento em batch otimizado** para melhor performance
- **Configuração flexível de confiança** para filtrar detecções
- **Visualização interativa** com bounding boxes coloridas
- **Otimização automática GPU/CPU** com fallback inteligente

### 📊 Análises e Relatórios
- **Estatísticas detalhadas** por frame e globais
- **Visualizações profissionais** com matplotlib/seaborn
- **Heatmap de posições** das pessoas detectadas
- **Distribuição de confiança** das detecções
- **Análise temporal** dos padrões de movimento

### 💾 Exportação e Integração
- **Múltiplos formatos** (CSV, JSON, Parquet)
- **Vídeo anotado** com todas as detecções
- **Relatório completo em Markdown** 
- **Metadados detalhados** do processamento

## 🛠️ Tecnologias Utilizadas

| Categoria | Tecnologias |
|-----------|-------------|
| **Core ML/CV** | YOLOv8 (Ultralytics), PyTorch, OpenCV |
| **Análise de Dados** | NumPy, Pandas, Matplotlib, Seaborn |
| **Ambiente** | Google Colab, Jupyter Notebook |

## 🚀 Instalação Rápida

### 1. Clone o repositório
```bash
git clone https://github.com/ThalesF01/Monitoramento-Pessoas-Video-openCV
cd Monitoramento-Pessoas-Video-openCV
```

### 2. Instale as dependências
```python
# No Google Colab ou Jupyter
!pip install ultralytics
!pip install opencv-python pandas matplotlib seaborn
!pip install torch torchvision
```

### 3. Execute o sistema
```python
# Configurar caminho do vídeo
VIDEO_PATH = "seu_video.mp4"

# Escolher uma opção de execução
results = run_simple_detection()                    # Opção simples
# results = run_complete_analysis_fixed(VIDEO_PATH)   # Análise completa  
# results = run_quick_test()                          # Teste rápido
```

## 📖 Guia de Uso Detalhado

### ⚙️ Configurações Principais

```python
# Configurações do modelo YOLOv8
MODEL_PATH = "yolov8n.pt"        # yolov8n.pt (rápido) | yolov8s.pt | yolov8m.pt (preciso)
CONF_THRESHOLD = 0.2             # Limiar de confiança (0.0 a 1.0)
BATCH_SIZE = 8                   # Frames processados simultaneamente
SHOW_EVERY_N = 1                 # Mostrar a cada N frames (1 = todos)

# Detecção automática de GPU/CPU
device = "cuda:0" if torch.cuda.is_available() else "cpu"
```

### 🎮 Opções de Execução

#### 🟢 Execução Simples
Para processamento direto com configurações padrão:
```python
detection_df, avg_confidence = run_simple_detection()
```

#### 🟡 Análise Completa
Para relatórios detalhados com otimização automática:
```python
results = run_complete_analysis_fixed(VIDEO_PATH)
```

#### 🔵 Teste Rápido
Para validação rápida (processamento reduzido):
```python
quick_results = run_quick_test()
```

### 📊 Exemplo de Saída

```
📹 Informações: 1920x1080, 45.2s, 25.0 FPS
🚀 Executando detecção simples...

Frame 150: 3 pessoas - Confidences: [87.2%, 92.5%, 78.9%]
Frame 300: 1 pessoas - Confidences: [95.1%]
Progresso: 85.2% - Frame 1210/1420

=== RESUMO FINAL ===
Frames processados (mostrados): 710
Confiança média geral: 84.67%
Total de pessoas detectadas: 1,247
```

## 📁 Estrutura do Projeto

```
deteccao-pessoas-yolov8/
├── 📓 sistema_deteccao_completo.ipynb    # Notebook principal
├── 📹 videos/                            # Pasta para vídeos de entrada
├── 📊 outputs/                           # Resultados gerados
│   ├── 🎬 output_video_with_detections.mp4
│   ├── 📋 people_detection_stats.csv
│   ├── 📄 people_detection_stats.json
│   └── 📊 detection_report_[timestamp].md
├── 📖 README.md                          # Este arquivo
└── 📋 requirements.txt                   # Dependências
```

## 📈 Funcionalidades Técnicas Avançadas

### 🏗️ Arquitetura do Sistema

#### **CÉLULA 1-2**: Configuração e Inicialização
- Instalação automática de dependências
- Detecção inteligente do ambiente (Colab/Local)
- Configuração otimizada de dispositivos

#### **CÉLULA 3**: Sistema de Desenho Inteligente
```python
def draw_box(frame, bbox, object_id=None, confidence=None, color=(0, 255, 0)):
    # Desenho adaptativo de bounding boxes
    # Posicionamento inteligente de labels
    # Proteção contra overflow de bordas
```

#### **CÉLULA 4**: Pipeline Principal de Detecção
```python
def detect_and_track_frames(video_path, conf_threshold=0.2, ...):
    # Processamento em batch otimizado
    # Validação automática de arquivos
    # Coleta de estatísticas em tempo real
    # Geração de vídeo anotado
```

#### **CÉLULA 5-7**: Análise e Exportação
- Visualizações estatísticas profissionais
- Exportação em múltiplos formatos
- Relatórios automatizados em Markdown

### 🎯 Otimizações de Performance

#### **Processamento em Batch**
- Agrupa frames para processamento simultâneo
- Reduz overhead de comunicação GPU/CPU
- Otimiza uso de memória

#### **Configuração Automática**
- Detecta melhor dispositivo disponível
- Ajusta parâmetros baseado no hardware
- Fallback inteligente CPU quando necessário

#### **Filtragem Inteligente**
- Processa apenas frames selecionados (show_every_n)
- Filtra detecções por confiança mínima
- Remove processamento desnecessário

## 📊 Análises Estatísticas Geradas

### 📈 Gráficos Automáticos
1. **Linha Temporal**: Pessoas detectadas por frame
2. **Histograma**: Distribuição de confiança das detecções  
3. **Heatmap**: Posições mais frequentes das pessoas
4. **Box Plot**: Estatísticas de confiança
5. **Análise Temporal**: Padrões ao longo do tempo

### 📋 Métricas Calculadas
- Total de pessoas detectadas
- Confiança média das detecções
- Pessoas por frame (média, mediana, máximo)
- Taxa de frames com detecções
- Distribuição espacial das detecções

## 🎨 Aplicações Práticas

### 🏢 Segurança e Monitoramento
- **CFTV Inteligente**: Alertas automáticos de presença
- **Controle de Acesso**: Monitoramento de áreas restritas
- **Detecção de Aglomerações**: Segurança em eventos

### 🏪 Análise Comercial
- **Contagem de Clientes**: Métricas de fluxo em lojas
- **Análise de Comportamento**: Padrões de movimento
- **Otimização de Layout**: Baseado em dados reais

### 🔬 Pesquisa e Desenvolvimento
- **Estudos Acadêmicos**: Análise comportamental
- **Mobilidade Urbana**: Planejamento de espaços
- **Validação de Algoritmos**: Benchmark de performance

## 🔧 Personalização e Configuração

### 🎛️ Parâmetros Configuráveis

| Parâmetro | Descrição | Valores Recomendados |
|-----------|-----------|---------------------|
| `CONF_THRESHOLD` | Confiança mínima | 0.15 (sensível) a 0.5 (conservador) |
| `BATCH_SIZE` | Frames por lote | 4 (precisão) a 32 (velocidade) |
| `SHOW_EVERY_N` | Frequência de processamento | 1 (completo) a 10 (rápido) |
| `MODEL_PATH` | Modelo YOLO | yolov8n.pt, yolov8s.pt, yolov8m.pt |

### 🏃‍♂️ Modos de Operação

#### **Modo Alta Precisão**
```python
config = {
    'conf_threshold': 0.15,
    'batch_size': 4,
    'show_every_n': 1,
    'model': 'yolov8m.pt'
}
```

#### **Modo Balanceado** (Recomendado)
```python
config = {
    'conf_threshold': 0.2,
    'batch_size': 8,
    'show_every_n': 2,
    'model': 'yolov8s.pt'
}
```

#### **Modo Rápido**
```python
config = {
    'conf_threshold': 0.3,
    'batch_size': 16,
    'show_every_n': 5,
    'model': 'yolov8n.pt'
}
```

## 🔍 Exemplos de Uso Avançado

### 📊 Análise Comparativa de Limiares
```python
# Testar diferentes configurações de confiança
thresholds = [0.1, 0.2, 0.3, 0.5]
comparison = compare_confidence_thresholds(VIDEO_PATH, thresholds)
```

### ⏱️ Análise de Padrões Temporais
```python
# Identificar padrões ao longo do tempo
temporal_stats = analyze_temporal_patterns(detection_df, fps=25)
```

### 🎯 Benchmark de Performance
```python
# Testar diferentes configurações de velocidade
benchmark_results = benchmark_processing_speeds()
```

## 📝 Arquivos de Saída

### 📊 Dados Estruturados
- **CSV**: `people_detection_stats.csv` - Dados tabulares para Excel/análises
- **JSON**: `people_detection_stats.json` - Estrutura preservada para APIs
- **Parquet**: `people_detection_stats.parquet` - Formato otimizado para Python

### 📹 Mídia Processada
- **Vídeo Anotado**: `output_video_with_detections.mp4` - Com bounding boxes
- **Frames Individuais**: `frame_XXXXXX.jpg` - Se habilitado

### 📄 Relatórios
- **Markdown**: `detection_report_[timestamp].md` - Relatório completo
- **Texto**: `people_detection_stats_summary.txt` - Resumo executivo

## 🐛 Troubleshooting

### ❌ Problemas Comuns

#### **CUDA Out of Memory**
```python
# Reduzir batch size
BATCH_SIZE = 2  # ou menor
```

#### **Arquivo de vídeo não encontrado**
```python
# Verificar se o arquivo existe
if not Path(VIDEO_PATH).exists():
    print(f"Arquivo não encontrado: {VIDEO_PATH}")
```

#### **Performance muito lenta**
```python
# Usar modo rápido
results = run_quick_test()  # Processa menos frames
```

### 💡 Dicas de Otimização

1. **Use GPU quando disponível**: Significativamente mais rápido
2. **Ajuste show_every_n**: Para vídeos longos, use valores maiores (3-5)
3. **Escolha o modelo certo**: yolov8n (rápido) vs yolov8m (preciso)
4. **Monitore memória**: Reduza batch_size se necessário

---

<div align="center">

### 🌟 Se este projeto foi útil, considere dar uma estrela! ⭐

**Desenvolvido com ❤️ para demonstrar expertise em Visão Computacional e IA aplicada**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Latest-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

</div>
