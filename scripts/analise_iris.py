#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Análise de Dados com Pandas e Visualização com Matplotlib
Dataset: Iris (Planta Íris)
"""

# Importação das bibliotecas necessárias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os
import warnings
warnings.filterwarnings('ignore')

# Configuração do estilo dos gráficos
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Criar diretórios se não existirem
os.makedirs('data', exist_ok=True)
os.makedirs('images', exist_ok=True)

def carregar_dados():
    """Carrega e prepara o dataset Iris"""
    try:
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
        print("Dataset Iris carregado com sucesso!")
        return df
    except Exception as e:
        print(f"Erro ao carregar o dataset: {e}")
        return None

def explorar_dados(df):
    """Realiza análise exploratória dos dados"""
    print("\n=== EXPLORAÇÃO DOS DADOS ===")
    
    # Visualizar as primeiras linhas do dataset
    print("Primeiras 5 linhas do dataset:")
    print(df.head())
    
    # Explorar a estrutura do dataset
    print("\nInformações sobre o dataset:")
    print(df.info())
    print(f"\nFormato do dataset: {df.shape}")
    
    # Verificar valores missing
    print("\nValores missing em cada coluna:")
    print(df.isnull().sum())
    
    # Estatísticas descritivas básicas
    print("\nEstatísticas descritivas:")
    print(df.describe())
    
    return df

def analisar_dados(df):
    """Realiza análise dos dados"""
    print("\n=== ANÁLISE DOS DADOS ===")
    
    # Estatísticas descritivas das colunas numéricas
    print("Estatísticas descritivas detalhadas:")
    print(df.describe())
    
    # Agrupamento por espécie e cálculo da média das características
    grouped_species = df.groupby('species').mean()
    print("\nMédia das características por espécie:")
    print(grouped_species)
    
    # Padrões interessantes encontrados
    print("\nPrincipais descobertas:")
    print("1. Setosa tem pétalas significativamente menores que outras espécies")
    print("2. Virginica tem as sépalas mais longas em média")
    print("3. Versicolor tem medidas intermediárias na maioria das características")
    
    return grouped_species

def visualizar_dados(df):
    """Cria visualizações dos dados"""
    print("\n=== CRIAÇÃO DE VISUALIZAÇÕES ===")
    
    # Configuração da figura para os gráficos
    fig = plt.figure(figsize=(15, 12))
    
    # 1. Gráfico de linha - Tendência das médias por espécie
    plt.subplot(2, 2, 1)
    for species in df['species'].unique():
        species_data = df[df['species'] == species].mean(numeric_only=True)
        plt.plot(species_data.index[:4], species_data.values[:4], marker='o', label=species)
    plt.title('Média das Características por Espécie')
    plt.xlabel('Características')
    plt.ylabel('Valor Médio (cm)')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Gráfico de barras - Comparação do comprimento da sépala por espécie
    plt.subplot(2, 2, 2)
    species_means = df.groupby('species')['sepal length (cm)'].mean()
    species_means.plot(kind='bar', color=['skyblue', 'lightgreen', 'lightcoral'])
    plt.title('Comprimento Médio da Sépala por Espécie')
    plt.xlabel('Espécie')
    plt.ylabel('Comprimento Médio (cm)')
    plt.xticks(rotation=0)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Histograma - Distribuição do comprimento da pétala
    plt.subplot(2, 2, 3)
    df['petal length (cm)'].hist(bins=15, edgecolor='black', alpha=0.7)
    plt.title('Distribuição do Comprimento da Pétala')
    plt.xlabel('Comprimento da Pétala (cm)')
    plt.ylabel('Frequência')
    plt.grid(True, alpha=0.3)
    
    # 4. Gráfico de dispersão - Relação entre comprimento e largura da sépala
    plt.subplot(2, 2, 4)
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        plt.scatter(species_data['sepal length (cm)'], 
                    species_data['sepal width (cm)'], 
                    alpha=0.7, 
                    label=species,
                    c=colors[species])
    plt.title('Relação entre Comprimento e Largura da Sépala')
    plt.xlabel('Comprimento da Sépala (cm)')
    plt.ylabel('Largura da Sépala (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/visualizacoes_principais.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Visualizações adicionais para melhor compreensão dos dados
    fig = plt.figure(figsize=(15, 10))
    
    # Boxplot das características por espécie
    plt.subplot(2, 2, 1)
    df.boxplot(column='sepal length (cm)', by='species')
    plt.title('Distribuição do Comprimento da Sépala por Espécie')
    plt.suptitle('')  # Remove o título automático
    plt.grid(True, alpha=0.3)
    
    # Boxplot da largura da pétala por espécie
    plt.subplot(2, 2, 2)
    df.boxplot(column='petal width (cm)', by='species')
    plt.title('Distribuição da Largura da Pétala por Espécie')
    plt.suptitle('')  # Remove o título automático
    plt.grid(True, alpha=0.3)
    
    # Matriz de correlação
    plt.subplot(2, 2, 3)
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Matriz de Correlação entre Variáveis')
    
    # Gráfico de violino para comprimento da pétala
    plt.subplot(2, 2, 4)
    sns.violinplot(x='species', y='petal length (cm)', data=df)
    plt.title('Distribuição do Comprimento da Pétala por Espécie')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('images/visualizacoes_secundarias.png', dpi=300, bbox_inches='tight')
    plt.show()

def exportar_resultados(df):
    """Exporta resultados e conclusões"""
    print("\n=== EXPORTAÇÃO DE RESULTADOS ===")
    
    # Salvar o dataset limpo para referência futura
    df.to_csv('data/iris_cleaned.csv', index=False)
    print("Dataset limpo salvo como 'data/iris_cleaned.csv'")
    
    # Principais conclusões da análise
    print("\nPRINCIPAIS CONCLUSÕES DA ANÁLISE DO DATASET IRIS")
    print("="*50)
    
    # 1. Diferenças entre espécies
    setosa = df[df['species'] == 'setosa']
    versicolor = df[df['species'] == 'versicolor']
    virginica = df[df['species'] == 'virginica']
    
    print("\n1. DIFERENÇAS ENTRE ESPÉCIES:")
    print(f"- Setosa: Pétalas menores (comprimento médio: {setosa['petal length (cm)'].mean():.2f} cm)")
    print(f"- Versicolor: Valores intermediários (comprimento médio: {versicolor['petal length (cm)'].mean():.2f} cm)")
    print(f"- Virginica: Pétalas maiores (comprimento médio: {virginica['petal length (cm)'].mean():.2f} cm)")
    
    # 2. Correlações
    corr_petal = df['petal length (cm)'].corr(df['petal width (cm)'])
    corr_sepal = df['sepal length (cm)'].corr(df['sepal width (cm)'])
    
    print(f"\n2. CORRELAÇÕES:")
    print(f"- Entre comprimento e largura da pétala: {corr_petal:.3f} (forte correlação positiva)")
    print(f"- Entre comprimento e largura da sépala: {corr_sepal:.3f} (fraca correlação negativa)")
    
    # 3. Valores outliers
    print("\n3. OUTLIERS:")
    print("- Virginica apresenta alguns valores atípicos na largura da sépala")
    print("- Setosa mostra menor variabilidade nas medidas das pétalas")
    
    # 4. Padrões de separação
    print("\n4. PADRÕES DE SEPARAÇÃO:")
    print("- As espécies são mais facilmente separáveis pelas medidas das pétalas")
    print("- Setosa é claramente distinta das outras duas espécies")
    print("- Versicolor e Virginica têm algumas sobreposições nas medidas das sépalas")

def main():
    """Função principal"""
    print("Análise de Dados com Pandas e Visualização com Matplotlib")
    print("Dataset: Iris (Planta Íris)")
    print("="*60)
    
    # Carregar dados
    df = carregar_dados()
    if df is None:
        return
    
    # Explorar dados
    explorar_dados(df)
    
    # Analisar dados
    analisar_dados(df)
    
    # Visualizar dados
    visualizar_dados(df)
    
    # Exportar resultados
    exportar_resultados(df)
    
    print("\nAnálise concluída com sucesso!")

if __name__ == "__main__":
    main()