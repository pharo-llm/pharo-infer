"
""I manage the registration, discovery, loading, and unloading of AI models.
I keep a registry of known models, track the current backend, and can discover models from a directory.""
"
Class {
	#name : 'AIModelManager',
	#superclass : 'Object',
	#instVars : [
		'models',
		'modelsDirectory',
		'currentBackend'
	],
	#classInstVars : [
		'default'
	],
	#category : 'AI-PharoInfer',
	#package : 'AI-PharoInfer'
}

{ #category : 'accessing' }
AIModelManager class >> default [

	^ default ifNil: [ default := self new ]
]

{ #category : 'accessing' }
AIModelManager class >> reset [
	<Script>
	default := nil
]

{ #category : 'as yet unclassified' }
AIModelManager >> allModels [

	"Return all registered models"
	^ models values
]

{ #category : 'as yet unclassified' }
AIModelManager >> currentBackend [

	^ currentBackend ifNil: [ currentBackend := AILocalBackend new ]
]

{ #category : 'as yet unclassified' }
AIModelManager >> currentBackend: aBackend [

	currentBackend := aBackend
]

{ #category : 'as yet unclassified' }
AIModelManager >> discoverModelsInDirectory: aFileReference [
	"Register every .gguf file found directly in aFileReference."

	| discovered |
	discovered := OrderedCollection new.

	aFileReference exists ifFalse: [ ^ discovered ].

	(aFileReference children select: [ :file |
		file basename endsWith: '.gguf' ]) do: [ :file |
		discovered add: (self modelForFile: file) ].

	^ discovered
]

{ #category : 'as yet unclassified' }
AIModelManager >> initialize [

	super initialize.
	models := Dictionary new.
	modelsDirectory := FileLocator home / 'pharo-models'
]

{ #category : 'as yet unclassified' }
AIModelManager >> listModels [

	"Return a collection of all model names"
	^ models keys
]

{ #category : 'as yet unclassified' }
AIModelManager >> loadModel: modelNameOrPath [

	"Load a model by name or path"
	| model |

	"Try to find by name first"
	model := models at: modelNameOrPath ifAbsent: [ nil ].

	"If not found, try to load from file"
	model ifNil: [
		| fileRef |
		fileRef := modelNameOrPath asFileReference.
		fileRef exists ifTrue: [ model := self modelForFile: fileRef ] ].

	model ifNil: [
		Error signal: 'Model not found: ', modelNameOrPath asString ].

	model load.
	^ model
]

{ #category : 'as yet unclassified' }
AIModelManager >> modelNamed: aString [

	"Get a model by name"
	^ models at: aString ifAbsent: [ nil ]
]

{ #category : 'as yet unclassified' }
AIModelManager >> models [

	^ models
]

{ #category : 'as yet unclassified' }
AIModelManager >> modelsDirectory [

	^ modelsDirectory
]

{ #category : 'as yet unclassified' }
AIModelManager >> modelsDirectory: aFileReference [

	modelsDirectory := aFileReference
]

{ #category : 'as yet unclassified' }
AIModelManager >> registerModel: aModel [

	"Register a model with the manager"
	models at: aModel name put: aModel
]

{ #category : 'as yet unclassified' }
AIModelManager >> unloadAll [

	"Unload all loaded models"
	models values do: [ :model |
		model isLoaded ifTrue: [ model unload ] ]
]

{ #category : 'as yet unclassified' }
AIModelManager >> unloadModel: modelName [

	"Unload a model by name"
	| model |
	model := models at: modelName ifAbsent: [
		Error signal: 'Model not found: ', modelName ].
	model unload
]

{ #category : 'as yet unclassified' }
AIModelManager >> unregisterModel: modelName [

	"Unregister a model"
	| model |
	model := models at: modelName ifAbsent: [ ^ self ].
	model isLoaded ifTrue: [ model unload ].
	models removeKey: modelName
]

{ #category : 'private' }
AIModelManager >> modelForFile: aFileReference [
	"The registered model of that file, loaded or not, or a new one."

	| file model |
	file := aFileReference asFileReference.
	model := models values
		         detect: [ :each | each path notNil and: [ each path asFileReference fullName = file fullName ] ]
		         ifNone: [
			         | new |
			         new := AIModel fromFile: file.
			         new name: (self unusedNameFor: file).
			         self registerModel: new.
			         new ].
	model backend == self currentBackend ifFalse: [
		model unload.
		model backend: self currentBackend ].
	^ model
]

{ #category : 'private' }
AIModelManager >> unusedNameFor: aFile [
	"The file name, preceded by its folder when another file already has that name."

	^ {
		  aFile basenameWithoutExtension.
		  (aFile parent basename , '/' , aFile basenameWithoutExtension) }
		  detect: [ :each | (models includesKey: each) not ]
		  ifNone: [ aFile fullName ]
]
