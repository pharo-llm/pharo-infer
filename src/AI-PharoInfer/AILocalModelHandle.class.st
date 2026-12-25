"
I am a lightweight container for the two opaque pointers llama.cpp
hands us when a model is loaded: the model itself and an inference
context. I also remember the source file path so callers can inspect
what was loaded.

A llama.cpp context serves one answer at a time, so everything that uses my pointers
runs inside #critical:. Closing me makes the answer in progress stop at its next token,
and the C resources are freed only once nobody uses them.

My pointers are valid only in the Pharo session that created them: see #isStale.
"
Class {
	#name : 'AILocalModelHandle',
	#superclass : 'Object',
	#instVars : [
		'modelPtr',
		'ctxPtr',
		'path',
		'library',
		'contextSize',
		'batchSize',
		'session',
		'mutex',
		'owner',
		'closing'
	],
	#category : 'AI-PharoInfer',
	#package : 'AI-PharoInfer'
}

{ #category : 'accessing' }
AILocalModelHandle >> ctxPtr [
	^ ctxPtr
]

{ #category : 'accessing' }
AILocalModelHandle >> ctxPtr: anObject [
	ctxPtr := anObject
]

{ #category : 'lifecycle' }
AILocalModelHandle >> freeWith: aLibrary [

	ctxPtr ifNotNil: [
		ctxPtr isNull ifFalse: [ aLibrary llamaFree: ctxPtr ].
		ctxPtr := nil ].
	modelPtr ifNotNil: [
		modelPtr isNull ifFalse: [ aLibrary llamaModelFree: modelPtr ].
		modelPtr := nil ]
]

{ #category : 'accessing' }
AILocalModelHandle >> modelPtr [
	^ modelPtr
]

{ #category : 'accessing' }
AILocalModelHandle >> modelPtr: anObject [
	modelPtr := anObject
]

{ #category : 'accessing' }
AILocalModelHandle >> path [
	^ path
]

{ #category : 'accessing' }
AILocalModelHandle >> path: anObject [
	path := anObject
]

{ #category : 'initialization' }
AILocalModelHandle >> initialize [
	super initialize.
	session := SessionManager default currentSession.
	mutex := Semaphore forMutualExclusion.
	closing := false
]

{ #category : 'lifecycle' }
AILocalModelHandle >> close [
	"Free the C resources as soon as the answer in progress, if any, has stopped."

	closing := true.
	owner == Processor activeProcess ifTrue: [ ^ self ]. "Called from a token block: #critical: frees me on its way out."
	mutex critical: [ self freeWith: library ]
]

{ #category : 'lifecycle' }
AILocalModelHandle >> critical: aBlock [
	"Evaluate aBlock while nobody else uses my context."

	owner == Processor activeProcess ifTrue: [
		Error signal: 'This model is already answering. Ask the next question after the current answer ends, not from its token block.' ].
	^ mutex critical: [
		  self ensureUsable.
		  owner := Processor activeProcess.
		  aBlock ensure: [
			  owner := nil.
			  closing ifTrue: [ self freeWith: library ] ] ]
]

{ #category : 'lifecycle' }
AILocalModelHandle >> ensureUsable [
	"To be checked before native calls: using a dead pointer crashes the whole image."

	closing ifTrue: [ Error signal: 'The model was unloaded: ' , path asString ].
	self isStale ifTrue: [ Error signal: 'The image was restarted while the model was in use: ' , path asString ]
]

{ #category : 'testing' }
AILocalModelHandle >> isStale [
	"Whether my pointers belong to an earlier run of this image. Pharo sets them to null at startup."

	^ session ~~ SessionManager default currentSession or: [
		  modelPtr isNil or: [ modelPtr isNull or: [ ctxPtr isNil or: [ ctxPtr isNull ] ] ] ]
]

{ #category : 'accessing' }
AILocalModelHandle >> batchSize [
	^ batchSize
]

{ #category : 'accessing' }
AILocalModelHandle >> batchSize: anObject [
	batchSize := anObject
]

{ #category : 'accessing' }
AILocalModelHandle >> contextSize [
	^ contextSize
]

{ #category : 'accessing' }
AILocalModelHandle >> contextSize: anObject [
	contextSize := anObject
]

{ #category : 'accessing' }
AILocalModelHandle >> library [
	^ library
]

{ #category : 'accessing' }
AILocalModelHandle >> library: anObject [
	library := anObject
]
