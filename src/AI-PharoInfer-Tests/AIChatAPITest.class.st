Class {
	#name : 'AIChatAPITest',
	#superclass : 'TestCase',
	#instVars : [
		'file',
		'model'
	],
	#category : 'AI-PharoInfer-Tests-Tests',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Tests'
}

{ #category : 'private' }
AIChatAPITest >> request [

	^ AIChatCompletionRequest model: model name messages: { (AIChatMessage user: 'hello') }
]

{ #category : 'running' }
AIChatAPITest >> setUp [

	super setUp.
	file := FileLocator temp / 'chat-api-test.gguf'.
	file ensureCreateFile.
	model := AIModel fromFile: file.
	model backend: AIMockBackend new
]

{ #category : 'running' }
AIChatAPITest >> tearDown [

	AIModelManager default unregisterModel: model name.
	file ensureDelete.
	super tearDown
]

{ #category : 'tests' }
AIChatAPITest >> testDefaultFindsModelOfDefaultManager [

	| response |
	AIModelManager default registerModel: model.

	response := AIChatAPI default complete: self request.

	self assert: (response message content beginsWith: 'Mock response for: ').
	self assert: response model equals: model name
]

{ #category : 'tests' }
AIChatAPITest >> testInferenceEngineWithItsOwnManager [

	| manager engine response |
	manager := AIModelManager new.
	manager registerModel: model.
	engine := AIInferenceEngine new.
	engine modelManager: manager.

	response := AIChatAPI new
		            inferenceEngine: engine;
		            complete: self request.

	self assert: (response message content beginsWith: 'Mock response for: ')
]
